"""Example extension of GCExplainer at a designated node."""

from collections.abc import Callable
from functools import partial

from torch import Tensor

from cxai.components.cluster import Occlusion, designated_support
from cxai.components.definitions import OnInputs
from cxai.components.model import reference_sum_at
from cxai.components.positions import last, position_response
from cxai.components.spatial import (
    spatial_sum,
)
from cxai.components.vector import ProbeReconstruction
from cxai.extensions import extension
from cxai.extensions.compositions import relevance
from cxai.methods.gcexplainer import GCExplainer


@extension
def extend_gcexplainer(
    method: GCExplainer,
    *,
    ordered_states: Callable,
    calibration_states: Tensor,
):
    """Node states follow input localization order, with the designated node last."""
    decoder = ProbeReconstruction.fit(method.membership, calibration_states)
    phi = Occlusion(lambda w: method.g(decoder.decode(w)))
    method._install(
        dict(
            E=decoder.encode,
            D=decoder.decode,
            ell=OnInputs(
                position_response,
                lambda x, i: (method.membership(ordered_states(x)), i),
            ),
            alpha=last,
            phi=phi,
            rho=reference_sum_at(phi.score, calibration_states.new_zeros(method.k)),
            ell_attr=OnInputs.after(
                designated_support, ordered_states, method.attributions
            ),
            alpha_attr=partial(spatial_sum, dims=(0,)),
        ),
        relevance(method, phi, dims=(0,)),
    )
