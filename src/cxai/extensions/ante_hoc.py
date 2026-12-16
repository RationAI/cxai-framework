"""Architecture and replacement extensions of fitted ante-hoc concept models."""

from functools import partial

import torch

from cxai.catalogue.channels import sigmoid
from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.detectors import block_terms
from cxai.catalogue.localization import ActivationFromLocalization
from cxai.catalogue.model import reference_sum
from cxai.catalogue.positions import last, position_response
from cxai.catalogue.rules import (
    logit_mean,
    max_allocation,
    minimum_indicator,
    saturate,
)
from cxai.catalogue.spatial import capped_sum, spatial_max, spatial_sum
from cxai.catalogue.tokens import FixedAuxiliary, class_terms, replacement_relevance
from cxai.catalogue.vector import IntegratedGradients
from cxai.extensions import extension

from .compositions import (
    allocate,
    integrated_attribution,
    relevance,
    replicate,
    scaled_maps,
    transferred_maps,
)


def _terms(method):
    return partial(class_terms, weights=method.g.weight[: method.k])


@extension
def extend_mean_head(
    method,
    cell_logits,
    grid,
    *,
    logit_scale=1.0,
    logit_offset=0.0,
    hybrid=False,
    embedding=False,
    logic=False,
    example_representation=None,
):
    """Use the affine branch's per-cell logits to recover presence by logit averaging."""
    if logit_scale <= 0:
        raise ValueError("the localization logit scale must be positive")

    def display_cell(x, i):
        logits = (cell_logits(x)[..., i] - logit_offset) / logit_scale
        return logits.sigmoid(), x.shape[:2]

    maps = OnInputs(replicate, display_cell)
    readout = partial(logit_mean, grid=grid, scale=logit_scale, offset=logit_offset)
    extras = dict(ell=maps, alpha=readout)
    if method.sigma is None or method.inventory()["sigma"].native_scale:
        extras.update(sigma=sigmoid)
    if hybrid:
        ae = FixedAuxiliary(method.k, method.g.weight[method.k :] * 0)
        extras.update(
            E=ae.encode,
            D=ae.decode,
            r=OnInputs.after(
                partial(replacement_relevance, k=method.k, head=method.g),
                method.latent,
            ),
        )
    if logic:
        extras.update(
            tau=minimum_indicator,
            r=OnInputs.after(minimum_indicator, method.attributions),
            ell_attr=OnInputs.after(
                allocate, method.concept_localizations, method.attributions
            ),
            alpha_attr=capped_sum,
            ell_rel=OnInputs.after(
                allocate, method.concept_localizations, method.relevances
            ),
            alpha_rel=capped_sum,
        )
    else:
        phi = method.phi
        if embedding:
            ig = IntegratedGradients(method.g)
            phi = block_integrals(ig)
            extras.update(integrated_attribution(phi, ig, example_representation))
        elif phi is None:
            phi = _terms(method)
            extras.update(
                phi=phi,
                rho=partial(reference_sum, reference=method.g.bias),
            )
        extras.update(relevance(method, phi, dims=(0, 1), second=hybrid))
        if hybrid:
            extras.update(
                ell_rel=OnInputs.after(
                    allocate, method.concept_localizations, method.relevances
                ),
                alpha_rel=capped_sum,
            )
        extras.update(scaled_maps(method, dims=(0, 1)))
    method._install(extras, alternatives=("r",) if logic else ())


def block_integrals(ig):
    @realization(IntegratedGradients)
    def totals(w):
        return ig(w).reshape(-1, w.shape[-1]).sum(0)

    return totals


@extension
def extend_replacement(
    method,
    replacement,
    *,
    activation=sigmoid,
    detector_scores=None,
    coefficient_pair=False,
    structural=False,
    dims=(0, 1),
):
    """Assign detector drops and absolute attribution changes to the replaced regions."""
    extras = dict(sigma=activation)
    phi = method.phi
    if coefficient_pair:
        phi = block_terms
    elif phi is None:
        phi = _terms(method)
    if phi != method.phi:
        extras.update(
            phi=phi,
            rho=partial(
                reference_sum, reference=0 if coefficient_pair else method.g.bias
            ),
        )
    second = method.r is not None
    extras.update(relevance(method, phi, dims=dims, second=second))

    def detectors(x):
        return torch.stack([v.reshape(-1)[0] for v in method._blocks(x)])

    def arguments(x, i):
        return (
            x,
            lambda a: (detector_scores or detectors)(a)[i : i + 1],
            method.presences(x)[i : i + 1],
        )

    extras.update(
        ell=OnInputs(replacement.concept, arguments),
        alpha=partial(capped_sum, dims=dims),
        ell_attr=OnInputs(
            partial(replacement, absolute=True),
            lambda x: (x, method.attributions, method.attributions(x)),
        ),
        alpha_attr=partial(spatial_sum, dims=dims),
    )
    method._install(
        extras,
        alternatives=("phi", "rho", "ell") if structural or coefficient_pair else (),
    )


@extension
def extend_prototypes(
    method, *, focal=False, tree_fields=None, example_representation=None
):
    """Retain pre-pooling similarities and distribute pooled terms back to contributing cells."""
    tree = tree_fields is not None
    h = tree_fields if tree else method.latent
    bounded = method.sigma and not method.inventory()["sigma"].native_scale
    display = (lambda v: v) if bounded else (lambda v: saturate(v.relu()))
    ell = OnInputs(replicate, lambda x, i: (display(h(x)[..., i]), x.shape[:2]))
    extras = dict(ell=ell, alpha=spatial_max)
    if method.sigma is None or method.inventory()["sigma"].native_scale:
        extras.update(
            sigma=ActivationFromLocalization(display, spatial_max),
        )
    phi = method.phi
    if tree:
        phi = IntegratedGradients(method.g, reference=0.5)
        extras.update(integrated_attribution(phi, phi, example_representation))
        extras.update(scaled_maps(method, dims=(0, 1)))
    else:

        def cells(w):
            if focal:
                weight = method.g.weight
                return max_allocation(w, weight * w.amax((0, 1))) - weight * w / (
                    w.shape[0] * w.shape[1]
                )
            return max_allocation(w, phi(w))

        extras.update(transferred_maps(method, cells))
    extras.update(relevance(method, phi, dims=(0, 1)))
    method._install(extras, alternatives=("ell",))


@extension
def extend_sequence_classifier(method, responses):
    """Apply the bounded rectified readout at every token; the final position recovers presence."""
    ell = OnInputs(position_response, lambda x, i: (saturate(responses(x)), i))
    method._install(
        dict(sigma=saturate, ell=ell, alpha=last),
        scaled_maps(method, dims=(0,)),
        relevance(method, method.phi, dims=(0,)),
    )
