"""Public tensor compositions. Concept blocks occupy the final axis."""

from dataclasses import dataclass
from functools import partial
from math import isfinite
from typing import Callable

import torch

from .catalogue.channels import AffineHead, identity, sigmoid
from .catalogue.definitions import OnInputs, definition_of, realization
from .catalogue.detectors import norm_map
from .catalogue.dictionaries import LinearDictionary, SparseDictionary, sum_components
from .catalogue.localization import ActivationFromLocalization
from .catalogue.model import reference_sum, relevance_from_attribution
from .catalogue.positions import replicate
from .catalogue.rules import grad_input, rational_presence, rescale_native
from .catalogue.spatial import (
    GAP,
    NMF,
    allocate_relevance,
    capped_sum,
    mask,
    spatial_sum,
    transfer,
)
from .catalogue.vector import ProbeReconstruction, Suffix


@dataclass(frozen=True)
class FromLocalization:
    """Read presence from a bounded display of a single block, on a fixed grid."""

    aggregate: Callable
    size: tuple[int, int] | None = None

    def outputs(self, scope):
        if self.size is not None:
            if scope.operation("ell") != "concept-mask":
                raise ValueError("only a relative image mask accepts a grid here")
            Mask(self.size)
        elif not (
            getattr(scope, "block_display", None) is not None
            or (scope.operation("ell") == "norm-map" and not scope.native_only("ell"))
        ):
            raise ValueError("need a display of one block on a fixed grid")
        return dict(sigma=ActivationFromLocalization, alpha=self.aggregate)

    def bind(self, method):
        display = getattr(method.ell, "display", None)
        if self.size is not None:
            display = Mask(self.size)
        if display is None:
            raise ValueError("need a display of one block on a fixed grid")
        return dict(
            sigma=ActivationFromLocalization(display, self.aggregate),
            alpha=self.aggregate,
        )


@dataclass(frozen=True)
class BlockMap:
    """Display one concept block as a bounded field."""

    display: Callable

    def outputs(self, scope):
        return dict(ell=self.display)

    def bind(self, method):
        return dict(ell=_BlockLocalization(self.display, method._blocks))


@dataclass(frozen=True)
class _BlockLocalization:
    display: Callable
    blocks: Callable

    @property
    def __construction__(self):
        return definition_of(self.display)

    def __call__(self, x, i):
        field = self.display(self.blocks(x)[i])
        if not torch.isfinite(field).all() or field.min() < 0 or field.max() > 1:
            raise ValueError("a bounded concept map must have values in [0, 1]")
        return field


@realization(mask)
@dataclass(frozen=True)
class Mask:
    """ICE's relative coefficient mask on a fixed input grid."""

    size: tuple[int, int]

    def __post_init__(self):
        if len(self.size) != 2 or min(self.size) < 1:
            raise ValueError("expected a positive height and width for the image grid")

    def __call__(self, field):
        return mask(field, self.size)


@realization(norm_map)
@dataclass(frozen=True)
class FixedScaleNorm:
    """Bound each cell norm using a fixed positive scale and align to the input."""

    size: tuple[int, int]
    scale: float

    def __post_init__(self):
        if len(self.size) != 2 or min(self.size) < 1:
            raise ValueError("expected a positive height and width for the image grid")
        if not isfinite(self.scale) or self.scale <= 0:
            raise ValueError("expected a finite positive scale")

    def outputs(self, scope):
        if scope.operation("Ei") != "subspace":
            raise ValueError("a fixed norm display requires spatial subspace blocks")
        return dict(ell=norm_map)

    def bind(self, method):
        return BlockMap(self).bind(method)

    def __call__(self, field):
        t = norm_map(field)
        return replicate(rational_presence(t, scale=self.scale), self.size)


@dataclass(frozen=True)
class AffineAttribution:
    """Request exact affine block terms and the corresponding reference sum."""

    def outputs(self, scope):
        from .review.theory import AFFINE_DECODERS, AFFINE_HEADS

        if (
            scope.operation("g") not in AFFINE_HEADS
            or scope.operation("A") not in AFFINE_DECODERS
        ):
            raise ValueError("affine attribution requires an affine head and decoder")
        return dict(Phi=AffineTerms, rho=reference_sum)

    def bind(self, method):
        return dict(
            phi=AffineTerms(method.g, method.D),
            rho=partial(reference_sum, reference=affine_bias(method)),
        )


@dataclass(frozen=True)
class RelevanceFromAttribution:
    """Apply a bounded readout to the joint attribution vector."""

    readout: Callable

    def outputs(self, scope):
        if not scope.operation("Phi"):
            raise ValueError("relevance from attribution requires attribution terms")
        if scope.operation("tau"):
            raise ValueError("the attribution already has a relevance readout")
        return dict(tau=self.readout, r=relevance_from_attribution)

    def bind(self, method):
        return dict(tau=self.readout, r=_attribution_readout(method, self.readout))


class RescaleNativeActivation:
    """Retain the native scalar and add its invertible arctangent rescaling."""

    def outputs(self, scope):
        if not scope.native_only("sigma"):
            raise ValueError("expected a native activation without a bounded readout")
        return dict(sigma=rescale_native)

    def bind(self, method):
        return dict(sigma=partial(rescale_native, method.sigma_native))


class SigmoidActivation:
    """Read each signed separator margin as a soft presence."""

    def outputs(self, scope):
        if scope.operation("Ei") != "decision":
            raise ValueError("expected signed separator margins")
        return dict(sigma=sigmoid)

    def bind(self, method):
        return dict(sigma=sigmoid)


@dataclass(frozen=True)
class FitProbeDecoder:
    """Fit an affine decoder on calibration states using the existing separators."""

    states: torch.Tensor

    def outputs(self, scope):
        if scope.operation("Ei") != "decision":
            raise ValueError("expected a bank of affine separators")
        return dict(A=ProbeReconstruction)

    def bind(self, method):
        probes = method.pi.__self__
        if self.states.ndim != 2 or self.states.shape[1] != probes.directions.shape[1]:
            raise ValueError("calibration states must match the latent dimension")
        decoder = ProbeReconstruction.fit(probes, self.states)
        return dict(E=decoder.encode, D=decoder.decode)


class PixelRelevance:
    """Distribute bounded relevance using the magnitudes of pixel contributions."""

    def outputs(self, scope):
        if not (scope.operation("ellAttr") and scope.operation("tau")):
            raise ValueError(
                "pixel relevance needs an attribution map and a relevance readout"
            )
        return dict(ellRel=allocate_relevance, alphaRel=capped_sum)

    def bind(self, method):
        return dict(
            ell_rel=OnInputs.after(
                allocate_relevance, method.attribution_localization, method.relevances
            ),
            alpha_rel=capped_sum,
        )


class CellContributions:
    """Distribute the signed terms of a pooled dictionary over input pixels."""

    def outputs(self, scope):
        if (scope.operation("g"), scope.operation("Ei"), scope.operation("Phi")) != (
            "pooled-head",
            "nmf",
            "allocmean",
        ):
            raise ValueError("expected pooled per-cell dictionary contributions")
        return dict(ellAttr=transfer, alphaAttr=spatial_sum)

    def bind(self, method):
        return _cell_contributions(method)


def _cell_contributions(method):
    @realization(transfer)
    def pixels(x):
        return transfer(
            method.phi.per_cell(method.representations(x)), method.image_size(x)
        )

    return dict(ell_attr=pixels, alpha_attr=spatial_sum)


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
    head = method.g.head if type(method.g) is Suffix else method.g
    if not isinstance(head, (AffineHead, GAP)):
        raise ValueError("affine attribution requires a recognized affine head")
    owner = getattr(method.D, "__self__", None)
    if (
        isinstance(owner, (NMF, LinearDictionary, SparseDictionary))
        and method.D != owner.decode
    ):
        raise ValueError("affine attribution requires a recognized affine decoder")
    if isinstance(owner, ProbeReconstruction) and method.D == owner.decode:
        return head(owner.coefficients[-1])
    if method.D is identity or method.D is sum_components or isinstance(owner, NMF):
        return head.bias
    if isinstance(owner, (LinearDictionary, SparseDictionary)):
        return head.bias + (torch.zeros_like(head.weight) + owner.offset) @ head.weight
    raise ValueError("affine attribution requires a recognized affine decoder")


def _attribution_readout(method, relevance):
    @realization(relevance_from_attribution)
    def read(x):
        return relevance(method.attributions(x))

    return read
