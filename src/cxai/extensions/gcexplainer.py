"""Appendix C extension of GCExplainer at a designated node."""

from collections.abc import Callable
from functools import partial

from torch import Tensor

from cxai.catalogue.cluster import Occlusion, designated_support
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.model import relevance_from_attribution
from cxai.catalogue.positions import last, position_response
from cxai.catalogue.spatial import (
    allocate_relevance,
    capped_sum,
    magnitude,
    spatial_sum,
)
from cxai.catalogue.vector import ProbeReconstruction
from cxai.extensions import Adapter, Chosen, FromArchitecture, Principled
from cxai.variants.gcexplainer import GCExplainer


def extend_gcexplainer(
    method: GCExplainer,
    *,
    ordered_states: Callable,
    calibration_states: Tensor,
    enabled: bool = True,
):
    """Node states follow input localization order, with the designated node last."""
    decoder = ProbeReconstruction.fit(method.membership, calibration_states)
    phi = Occlusion(lambda w: method.g(decoder.decode(w)))
    method.install_extension(
        Principled(
            target="f_A",
            E=decoder.encode,
            D=decoder.decode,
            r=OnInputs.after(
                partial(relevance_from_attribution, phi=phi, tau=magnitude),
                method.representations,
            ),
            ell_rel=OnInputs.after(
                partial(allocate_relevance, dims=(0,)),
                method.attribution_localization,
                method.relevances,
            ),
            alpha_rel=partial(capped_sum, dims=(0,)),
        ),
        FromArchitecture(
            ell=OnInputs(
                position_response,
                lambda x, i: (method.membership(ordered_states(x)), i),
            ),
            alpha=last,
        ),
        Adapter(
            target="f_A",
            phi=phi,
            ell_attr=OnInputs.after(
                designated_support, ordered_states, method.attributions
            ),
            alpha_attr=partial(spatial_sum, dims=(0,)),
        ),
        Chosen(target="f_A", tau=magnitude),
        enabled=enabled,
    )
