"""Appendix C extension of TCAV. POS continues to explain the original score."""

from functools import partial

from torch import Tensor

from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.spatial import RegionReplacement, capped_sum, magnitude, spatial_sum
from cxai.catalogue.vector import IntegratedGradients, ProbeReconstruction
from cxai.extensions import Adapter, Chosen, Principled
from cxai.extensions.from_attribution import relevance_from_localized_attribution
from cxai.variants.tcav import TCAV


def extend_tcav(
    method: TCAV,
    *,
    calibration_states: Tensor,
    replacement: RegionReplacement,
    steps: int = 16,
    enabled: bool = True,
) -> None:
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
    method.install_extension(
        Principled(E=reconstruction.encode, D=reconstruction.decode),
        relevance_from_localized_attribution(method, magnitude, decoded_phi=phi),
        Adapter(
            target="f_A",
            phi=phi,
            ell=concept_map,
            alpha=capped_sum,
            ell_attr=attribution_map,
            alpha_attr=spatial_sum,
        ),
        Chosen(target="f_A", tau=magnitude),
        enabled=enabled,
    )
