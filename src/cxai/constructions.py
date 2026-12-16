"""Public tensor compositions. Concept blocks occupy the final axis."""

from dataclasses import dataclass
from functools import partial
from typing import Callable

import torch

from .catalogue.channels import AffineHead, identity
from .catalogue.cluster import Occlusion
from .catalogue.definitions import OnInputs, realization
from .catalogue.dictionaries import LinearDictionary, SparseDictionary, sum_components
from .catalogue.localization import ActivationFromLocalization
from .catalogue.model import reference_sum, relevance_from_attribution
from .catalogue.rules import grad_input
from .catalogue.spatial import (
    GAP,
    NMF,
    allocate_relevance,
    capped_sum,
    mask,
    spatial_sum,
    transfer,
)
from .framework import Attribution


@dataclass(frozen=True)
class FromLocalization:
    """Read presence from a bounded display of a single block, on a fixed grid."""

    aggregate: Callable
    size: tuple[int, int] | None = None


@dataclass(frozen=True)
class Mask:
    """ICE's relative coefficient mask on a fixed input grid."""

    size: tuple[int, int]

    def __post_init__(self):
        if len(self.size) != 2 or min(self.size) < 1:
            raise ValueError("expected a positive height and width for the image grid")

    def __call__(self, field):
        return mask(field, self.size)


@dataclass(frozen=True)
class AffineAttribution:
    """Request exact affine block terms and the corresponding reference sum."""


@realization(grad_input)
@dataclass(frozen=True)
class AffineTerms:
    """For an affine score its linear part on each block is gradient times input."""

    head: Callable
    decoder: Callable

    def __call__(self, w):
        return (
            grad_input(lambda v: self.head(self.decoder(v)), w)
            .reshape(-1, w.shape[-1])
            .sum(0)
        )


def affine_bias(method):
    """Recognize only decoder/head pairs with a known affine extension."""
    if not isinstance(method.g, (AffineHead, GAP)):
        raise ValueError("affine attribution requires a recognized affine head")
    owner = getattr(method.D, "__self__", None)
    if (
        isinstance(owner, (NMF, LinearDictionary, SparseDictionary))
        and method.D != owner.decode
    ):
        raise ValueError("affine attribution requires a recognized affine decoder")
    if method.D is identity or method.D is sum_components or isinstance(owner, NMF):
        return method.g.bias
    if isinstance(owner, (LinearDictionary, SparseDictionary)):
        return (
            method.g.bias
            + (torch.zeros_like(method.g.weight) + owner.offset) @ method.g.weight
        )
    raise ValueError("affine attribution requires a recognized affine decoder")


def _attribution_readout(method, relevance):
    @realization(relevance_from_attribution)
    def read(x):
        return relevance(method.attributions(x))

    return read


def compose(
    method,
    *,
    activation=None,
    localization=None,
    attribution=None,
    recovery=None,
    relevance=None,
    localize=False,
):
    """Bind new operations to an independent realization, preserving existing components."""
    extras = {}

    def add(key, operation):
        if not callable(operation):
            raise TypeError(f"{key} must be callable")
        if key in extras:
            raise ValueError(f"{key} is already specified")
        extras[key] = operation

    if localization is not None:
        if not callable(localization):
            raise TypeError("localization must be callable on a concept block")
        method._block_display = localization

        def display(x, i):
            field = localization(method._blocks(x)[i])
            if not torch.isfinite(field).all() or field.min() < 0 or field.max() > 1:
                raise ValueError("a bounded concept map must have values in [0, 1]")
            return field

        add("ell", display)
        if isinstance(localization, Mask):
            method._image_grid = localization.size

    if isinstance(activation, FromLocalization):
        display = getattr(method, "_block_display", None)
        if activation.size is not None:
            if not isinstance(method.ell, OnInputs) or method.ell.apply is not mask:
                raise ValueError("only a relative image mask accepts a grid here")
            display = Mask(activation.size)
            method._image_grid = activation.size
        if display is None:
            raise ValueError(
                "need a display that factors through one block on a fixed grid"
            )
        add("alpha", activation.aggregate)
        add("sigma", ActivationFromLocalization(display, activation.aggregate))
    elif activation is not None:
        if not callable(activation):
            raise TypeError("activation must be callable")
        add("sigma", lambda v, i: activation(v))

    if isinstance(attribution, Attribution):
        if recovery is not None or relevance is not None:
            raise ValueError("the attribution already supplies recovery and relevance")
        attribution, recovery, relevance = (
            attribution.phi,
            attribution.rho,
            attribution.tau,
        )

    if attribution is not None:
        if method.D is None and isinstance(attribution, (AffineAttribution, Occlusion)):
            raise ValueError("an induced attribution needs a decoder")
        if isinstance(attribution, AffineAttribution):
            bias = affine_bias(method)
            if recovery is not None:
                raise ValueError("AffineAttribution already supplies recovery")
            recovery = partial(reference_sum, reference=bias)
            attribution = AffineTerms(method.g, method.D)
        if isinstance(attribution, Occlusion):
            attribution = attribution.bind(lambda w: method.g(method.D(w)))
        add("phi", attribution)
    if (
        (recovery is not None or relevance is not None)
        and method.phi is None
        and attribution is None
    ):
        raise ValueError("recovery and attribution-based relevance require phi")
    if recovery is not None:
        add("rho", recovery)
    if relevance is not None:
        if method.r and not method.inventory()["r"].native_scale:
            raise ValueError("a bounded relevance is already specified")
        add("tau", relevance)
        add("r", _attribution_readout(method, relevance))
    if localize:
        # A sum-preserving pixel allocation is distinct from MCD's interpolated map.
        phi = attribution if attribution is not None else method.phi
        if not isinstance(method.g, GAP) or not hasattr(phi, "per_cell"):
            raise ValueError("pixel allocation requires a pooled per-cell attribution")

        @realization(transfer)
        def pixels(x):
            return transfer(
                method.phi.per_cell(method.representations(x)), method.image_size(x)
            )

        add("ell_attr", pixels)
        add("alpha_attr", spatial_sum)
        if relevance is not None or method.tau is not None:
            add(
                "ell_rel",
                OnInputs.after(
                    allocate_relevance,
                    method.attribution_localization,
                    method.relevances,
                ),
            )
            add("alpha_rel", capped_sum)
    if not extras:
        raise ValueError("no components supplied")
    method._install(extras)
