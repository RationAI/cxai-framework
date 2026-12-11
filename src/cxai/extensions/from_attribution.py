"""Relevance and its localization from a method's localized attributions."""

from functools import partial

from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.model import relevance_from_attribution
from cxai.catalogue.spatial import allocate_relevance, capped_sum
from cxai.extensions import Principled


def relevance_from_localized_attribution(method, tau, *, decoded_phi=None):
    """Apply τ to the attributions and distribute relevance over their absolute pixel terms."""
    phi = method.phi if decoded_phi is None else decoded_phi
    relevance = OnInputs.after(
        partial(relevance_from_attribution, phi=phi, tau=tau),
        method.representations,
    )
    # Preserve the original-score relevance when a second target is explained.
    slot = "r" if decoded_phi is None else "r_dec"
    target = method.inventory()["phi"].target if decoded_phi is None else "f_A"
    localization = OnInputs.after(
        allocate_relevance,
        method.attribution_localization,
        method.relevances if decoded_phi is None else relevance,
    )
    return Principled(
        target=target, **{slot: relevance}, ell_rel=localization, alpha_rel=capped_sum
    )
