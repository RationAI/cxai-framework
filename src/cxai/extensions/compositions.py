"""Appendix C compositions shared across fitted model decompositions."""

from functools import partial

import torch

from cxai.catalogue.channels import signed_field
from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.model import relevance_from_attribution
from cxai.catalogue.positions import position_response
from cxai.catalogue.spatial import (
    allocate_relevance,
    capped_sum,
    magnitude,
    spatial_sum,
    transfer,
)
from cxai.catalogue.tokens import scale_tokens
from cxai.extensions import Adapter, Chosen, Principled


@realization(position_response)
def replicate(field, size):
    """Replicate latent cells onto the input grid with nearest-cell assignment."""
    h, w = size
    rows = torch.arange(h, device=field.device) * field.shape[0] // h
    cols = torch.arange(w, device=field.device) * field.shape[1] // w
    return field[rows[:, None], cols]


@realization(scale_tokens)
def allocate(weights, target):
    """Distribute a scalar or structured concept attribution over its spatial support."""
    dims = tuple(range(weights.ndim - 1))
    mass = weights.sum(dims)
    if (weights < 0).any() or ((mass == 0) & (target != 0)).any():
        raise ValueError("nonzero target requires positive allocation mass")
    shares = weights / torch.where(mass > 0, mass, 1)
    if target.ndim == 2:
        shares = shares.unsqueeze(-2)
    return shares * target


def relevance(method, phi, target, *, dims, second=False):
    """Compose the chosen attribution with MAG and localize it on the signed field."""
    local = OnInputs.after(
        partial(relevance_from_attribution, phi=phi, tau=magnitude),
        method.representations,
    )
    return dict(
        **Chosen(target=target, tau=magnitude),
        **Principled(
            target=target,
            **{"r_dec" if second else "r": local},
            ell_rel=OnInputs.after(
                partial(allocate_relevance, dims=dims),
                method.attribution_localization,
                local,
            ),
            alpha_rel=partial(capped_sum, dims=dims),
        ),
    )


def scaled_maps(method, target, *, dims):
    return Adapter(
        target=target,
        ell_attr=OnInputs.after(
            allocate, method.concept_localizations, method.attributions
        ),
        alpha_attr=partial(spatial_sum, dims=dims),
    )


def transferred_maps(method, cells, target, origin):
    return origin(
        target=target,
        ell_attr=OnInputs(
            transfer, lambda x: (cells(method.representations(x)), x.shape[:2])
        ),
        alpha_attr=spatial_sum,
    )


def token_maps(method, cells, target):
    return Adapter(
        target=target,
        ell_attr=OnInputs.after(
            signed_field, lambda x: cells(method.representations(x))
        ),
        alpha_attr=partial(spatial_sum, dims=(0,)),
    )
