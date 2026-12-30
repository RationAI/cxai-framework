"""Example extension of TCAV. POS continues to explain the original score."""

from functools import partial

from torch import Tensor

from cxai.components.definitions import OnInputs
from cxai.components.spatial import RegionReplacement, capped_sum, spatial_sum
from cxai.components.vector import IntegratedGradients, ProbeReconstruction
from cxai.extensions import extension
from cxai.extensions.compositions import relevance
from cxai.methods.tcav import TCAV


@extension
def extend_tcav(
    method: TCAV,
    *,
    calibration_states: Tensor,
    replacement: RegionReplacement,
    steps: int = 16,
):
    """Fit the decoder once. IG on the decoded score uses zero separator distances as reference."""
    reconstruction = ProbeReconstruction.fit(method.separators, calibration_states)
    phi = IntegratedGradients(lambda w: method.g(reconstruction.decode(w)), steps)

    def detector_arguments(x, i):
        def detector(image):
            return method.representations(image)[i : i + 1]

        return x, detector, method.presences(x)[i : i + 1]

    # One component for one detector; the rule itself allocates on the image grid.
    concept_map = OnInputs(replacement.concept, detector_arguments)
    attribution_map = OnInputs(
        partial(replacement, absolute=True),
        lambda x: (x, method.attributions, method.attributions(x)),
    )
    method._install(
        relevance(method, phi, dims=(0, 1), second=True),
        dict(
            E=reconstruction.encode,
            D=reconstruction.decode,
            phi=phi,
            rho=phi.recovery_like(reconstruction.encode(calibration_states[0])),
            ell=concept_map,
            alpha=capped_sum,
            ell_attr=attribution_map,
            alpha_attr=spatial_sum,
        ),
    )
