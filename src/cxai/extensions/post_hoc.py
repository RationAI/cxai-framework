"""Example extensions of probe banks, dictionary methods and token decompositions."""

from functools import partial

import torch

from cxai.catalogue.channels import sigmoid
from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.detectors import norm_map, on_support, threshold_display
from cxai.catalogue.localization import ActivationFromLocalization
from cxai.catalogue.model import Layer, reference_sum, reference_sum_at
from cxai.catalogue.positions import last, position_response, replicate
from cxai.catalogue.rules import grad_input, saturate
from cxai.catalogue.spatial import (
    capped_sum,
    mask,
    spatial_max,
    spatial_mean,
    spatial_sum,
)
from cxai.catalogue.tokens import FixedAuxiliary
from cxai.catalogue.vector import IntegratedGradients, ProbeReconstruction, Suffix
from cxai.framework import Decomposition
from cxai.extensions import extension

from .ante_hoc import block_integrals
from .compositions import (
    allocate,
    integrated_attribution,
    relevance,
    scaled_maps,
    token_maps,
    transferred_maps,
)


def fit_probe_decoder(method, states):
    def encode(z):
        return torch.stack([method.pi(z, i) for i in range(method.k)], -1)

    return ProbeReconstruction.fit(encode, states)


@extension
def extend_vector_probe(method, states, replacement):
    fit = fit_probe_decoder(method, states)
    phi = IntegratedGradients(lambda w: method.g(fit.decode(w)))
    extras = dict(E=fit.encode, D=fit.decode)
    if method.sigma is None:
        extras.update(sigma=sigmoid)

    def arguments(x, i):
        return (
            x,
            lambda a: method.representations(a)[i : i + 1],
            method.presences(x)[i : i + 1],
        )

    extras.update(
        phi=phi,
        rho=phi.recovery_like(fit.encode(states[0])),
        ell=OnInputs(replacement.concept, arguments),
        alpha=capped_sum,
        ell_attr=OnInputs(
            partial(replacement, absolute=True),
            lambda x: (x, method.attributions, method.attributions(x)),
        ),
        alpha_attr=spatial_sum,
    )
    extras.update(relevance(method, phi, dims=(0, 1), second=True))
    method._install(extras, alternatives=("ell",))


@extension
def extend_spatial_probes(
    method, states, size, *, example_representation=None, directional=False
):
    """Fit shared cellwise LS and use the exact same mask to define each activation."""
    fit = fit_probe_decoder(method, states)
    extras = dict(E=fit.encode, D=fit.decode, alpha=spatial_max)
    if directional:

        def display(v, i):
            return threshold_display(v, size, 0.0)

        extras.update(
            ell=OnInputs(
                threshold_display,
                lambda x, i: (method.representations(x)[..., i], size, 0.0),
            ),
        )
    else:

        def display(v, i):
            return method.display(v, size, i)

    @realization(ActivationFromLocalization)
    def activation(v, i):
        return spatial_max(display(v, i))

    extras.update(sigma=activation)
    if directional:
        phi = method.phi
        extras.update(
            rho=partial(reference_sum, reference=method.g.bias),
        )

        def cells(w):
            return w * method.weights / (w.shape[0] * w.shape[1])
    else:
        cells = IntegratedGradients(lambda w: method.g(fit.decode(w)))
        phi = block_integrals(cells)
        extras.update(integrated_attribution(phi, cells, example_representation))
    extras.update(transferred_maps(method, cells))
    extras.update(relevance(method, phi, dims=(0, 1)))
    method._install(extras, alternatives=("ell_attr",) if directional else ())


@extension
def extend_spatial_dictionary(
    method, *, kind, size, output=0, example_representation=None
):
    """Localize the observed coefficient fields, then aggregate the same display for presence."""
    extras = {}
    if kind == "face":
        dictionary = method.dictionary
        original_head = method.g
        extras.update(
            model=Decomposition(
                Layer(method.features), Suffix(lambda z: original_head(z.mean((0, 1))))
            ),
            E=dictionary.encode,
            D=dictionary.decode,
            pi=dictionary.probe,
        )

        def score(w):
            return original_head(dictionary.decode(w).mean((0, 1)))[output]

        cells = partial(grad_input, score)

        @realization(grad_input)
        def phi(w):
            return cells(w).sum((0, 1))

        extras.update(phi=phi)
        if example_representation is not None:
            reference = torch.zeros_like(example_representation)
            extras.update(
                rho=reference_sum_at(score, reference),
            )
    elif kind == "conceptshap":
        cells = IntegratedGradients(lambda w: method.g(method.D(w)))
        phi = block_integrals(cells)
        extras.update(integrated_attribution(phi, cells, example_representation))
    else:
        phi = method.phi
    if kind == "conceptshap":

        def display(v):
            return mask(v, size)

        ell = OnInputs(mask, lambda x, i: (method.representations(x)[..., i], size))
        alpha = spatial_mean
    elif kind == "mcd":

        @realization(norm_map)
        def display(v):
            return replicate(saturate(norm_map(v)), size)

        ell = OnInputs.after(display, lambda x, i: method.representations(x)[..., i])
        alpha = spatial_max

        def cells(w):
            return torch.einsum("...dk,d->...k", w, method.g.weight) / (
                w.shape[0] * w.shape[1]
            )
    else:

        @realization(replicate)
        def display(v):
            return replicate(
                saturate(v.relu()) if kind == "face" else v.sigmoid(), size
            )

        ell = OnInputs.after(display, lambda x, i: method.representations(x)[..., i])
        alpha = spatial_max
    extras.update(
        sigma=ActivationFromLocalization(display, alpha),
        ell=ell,
        alpha=alpha,
    )
    if kind != "crp":
        extras.update(transferred_maps(method, cells))
    extras.update(relevance(method, phi, dims=(0, 1)))
    method._install(
        extras,
        alternatives=("model", "pi", "E", "D", "ell_attr")
        if kind == "face"
        else ("ell_attr",),
    )


@extension
def extend_segments(method):
    @realization(saturate)
    def sigma(v, i):
        return saturate(v.norm())

    ell = OnInputs(on_support, lambda x, i: (x[1], method.presences(x)[i]))

    @realization(on_support)
    def allocation(x):
        support = x[1]
        if not support.any():
            raise ValueError("the designated segment must be nonempty")
        return support[..., None] * method.attributions(x) / support.sum()

    method._install(
        dict(
            sigma=sigma,
            ell=ell,
            alpha=spatial_max,
            ell_attr=allocation,
            alpha_attr=spatial_sum,
        ),
        relevance(method, method.phi, dims=(0, 1)),
        alternatives=("ell_attr",),
    )


@extension
def extend_crop_dictionary(method, *, example_representation=None):
    source = method.ell
    phi = IntegratedGradients(lambda w: method.g(method.D(w)))

    def args(x, i):
        field = source(x, i).reshape(-1, 1)
        return field, method.presences(x)[i : i + 1]

    @realization(allocate)
    def ell(x, i):
        return allocate(*args(x, i)).reshape(x.shape[:2])

    method._install(
        dict(sigma=saturate, ell=ell, alpha=capped_sum),
        integrated_attribution(phi, phi, example_representation),
        scaled_maps(method, dims=(0, 1)),
        relevance(method, phi, dims=(0, 1)),
        alternatives=("ell",),
    )


@extension
def extend_token_dictionary(
    method,
    *,
    example_representation=None,
    auxiliary=None,
    selected_prefix=None,
    groups=False,
    validate_input=None,
    steps=16,
):
    """Completion fixes an auxiliary reference; a whole residual-stream cut decodes directly."""
    dictionary = method.dictionary
    extras = {}
    if auxiliary is not None:

        @realization(FixedAuxiliary)
        def encode(z):
            return dictionary.encode(z[0])

        @realization(FixedAuxiliary)
        def decode(w):
            return dictionary.decode(w), auxiliary(w)

        extras.update(
            E=encode,
            D=decode,
        )
    else:
        decode = method.D
    ig = IntegratedGradients(lambda w: method.g(decode(w)), steps=steps)
    if selected_prefix:
        ell = OnInputs(
            position_response,
            lambda x, i: (
                torch.stack(
                    [selected_prefix(x[: j + 1]) for j in range(len(x))]
                ).sigmoid(),
                i,
            ),
        )
        extras.update(
            sigma=sigmoid,
            ell=ell,
            alpha=last,
        )
        phi = ig
        extras.update(scaled_maps(method, dims=(0,)))
    else:
        display = (lambda v: saturate(v.norm(dim=-1))) if groups else saturate
        if groups:

            @realization(norm_map)
            def ell(x, i):
                return display(method.representations(x)[..., i])
        else:
            ell = OnInputs(
                position_response, lambda x, i: (saturate(method.representations(x)), i)
            )
        extras.update(
            sigma=ActivationFromLocalization(display, spatial_max),
            ell=ell,
            alpha=spatial_max,
        )

        def cells(w):
            terms = ig(w)
            return terms.sum(-2) if groups else terms

        phi = block_integrals(ig)
        extras.update(token_maps(method, cells))
    extras.update(
        integrated_attribution(phi, ig, example_representation),
        **relevance(method, phi, dims=(0,)),
    )
    method._install(extras, validate_input=validate_input)
