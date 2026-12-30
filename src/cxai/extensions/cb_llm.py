"""Example fixed-reference extension of the generative concept bottleneck."""

from functools import partial

from torch import Tensor

from cxai.components.channels import sigmoid
from cxai.components.definitions import OnInputs
from cxai.components.model import reference_sum_at, relevance_from_attribution
from cxai.components.positions import last
from cxai.components.spatial import capped_sum, magnitude, spatial_sum
from cxai.components.tokens import (
    FixedAuxiliary,
    bounded_token_localizator,
    class_terms,
    replacement_relevance,
    scale_tokens,
)
from cxai.extensions import extension
from cxai.methods.cbllm_gen import GenerativeCBLLM


@extension
def extend_cb_llm(method: GenerativeCBLLM, *, reference: Tensor):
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
    method._install(
        dict(
            E=decoder.encode,
            D=decoder.decode,
            sigma=sigmoid,
            ell=bounded_token_localizator(method.native_maps),
            alpha=last,
            phi=terms,
            rho=reference_sum_at(
                lambda w: head(decoder.decode(w)), reference.new_zeros(k)
            ),
            tau=magnitude,
            r_dec=decoded_relevance,
            ell_attr=OnInputs.after(
                scale_tokens, method.concept_localizations, method.attributions
            ),
            alpha_attr=partial(spatial_sum, dims=(0,)),
        ),
        dict(
            r=OnInputs.after(
                partial(replacement_relevance, k=k, head=head), method.latent
            ),
            ell_rel=OnInputs.after(
                scale_tokens, method.concept_localizations, method.relevances
            ),
            alpha_rel=partial(capped_sum, dims=(0,)),
        ),
    )
