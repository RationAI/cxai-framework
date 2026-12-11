"""Appendix C fixed-reference extension of the generative concept bottleneck."""

from functools import partial

from torch import Tensor

from cxai.catalogue.channels import sigmoid
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.model import relevance_from_attribution
from cxai.catalogue.positions import last
from cxai.catalogue.spatial import capped_sum, magnitude, spatial_sum
from cxai.catalogue.tokens import (
    FixedAuxiliary,
    bounded_token_localizator,
    class_terms,
    replacement_relevance,
    scale_tokens,
)
from cxai.extensions import Adapter, Chosen, FromArchitecture, Principled
from cxai.inventory import Entry
from cxai.variants.cb_llm import GenerativeCBLLM


def extend_cb_llm(method: GenerativeCBLLM, *, reference: Tensor, enabled=True):
    """Hold the auxiliary branch fixed when attributing the chosen vocabulary logit."""
    head, k = method.g, method.k
    if reference.shape != head.weight[k:].shape:
        raise ValueError("the reference must match the auxiliary block")
    decoder = FixedAuxiliary(k, reference)
    terms = partial(class_terms, weights=head.weight[:k])
    decoded_relevance = OnInputs.after(
        partial(relevance_from_attribution, phi=terms, tau=magnitude),
        method.representations,
    )
    method.install_extension(
        Principled(target="f_ref", sigma=sigmoid, r_dec=decoded_relevance),
        FromArchitecture(
            target="f_ref", phi=terms, ell=bounded_token_localizator(method.native_maps)
        ),
        Chosen(target="f_ref", tau=magnitude),
        {"alpha": Entry(last, "derived")},
        Adapter(
            target="f_ref",
            E=decoder.encode,
            D=decoder.decode,
            ell_attr=OnInputs.after(
                scale_tokens, method.concept_localizations, method.attributions
            ),
            alpha_attr=partial(spatial_sum, dims=(0,)),
        ),
        Adapter(
            target="f",
            r=OnInputs.after(
                partial(replacement_relevance, k=k, head=head), method.latent
            ),
            ell_rel=OnInputs.after(
                scale_tokens, method.concept_localizations, method.relevances
            ),
            alpha_rel=partial(capped_sum, dims=(0,)),
        ),
        enabled=enabled,
    )
