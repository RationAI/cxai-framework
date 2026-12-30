"""Example extension of token-wise difference-in-means detection."""

from functools import partial

import torch
from torch import Tensor

from cxai.components.channels import signed_field
from cxai.components.definitions import OnInputs
from cxai.components.localization import ActivationFromLocalization
from cxai.components.spatial import (
    spatial_max,
    spatial_sum,
)
from cxai.components.tokens import bounded_token_localizator
from cxai.components.vector import IntegratedGradients, ProbeReconstruction
from cxai.extensions import extension
from cxai.extensions.compositions import relevance
from cxai.methods.axbench import AxBenchDiM


@extension
def extend_axbench(
    method: AxBenchDiM, *, calibration_states: Tensor, steps=16, reference_length=1
):
    """Fit a shared token decoder and attribute the decoded logit from a zero field.

    RS fixes the score of the zero field at reference_length. For heads whose
    zero-field score varies with length, configure that length per target.
    """
    decoder = ProbeReconstruction.fit(method.probes, calibration_states)
    integrated = IntegratedGradients(lambda w: method.g(decoder.decode(w)), steps)
    phi = integrated.token_totals
    maximum = partial(spatial_max, dim=0)
    method._install(
        dict(
            E=decoder.encode,
            D=decoder.decode,
            sigma=ActivationFromLocalization(torch.sigmoid, maximum),
            ell=bounded_token_localizator(method.native_maps),
            alpha=maximum,
            phi=phi,
            rho=integrated.recovery_like(
                calibration_states.new_zeros(reference_length, method.k)
            ),
            ell_attr=OnInputs.after(
                signed_field, lambda x: integrated(method.representations(x))
            ),
            alpha_attr=partial(spatial_sum, dims=(0,)),
        ),
        relevance(method, phi, dims=(0,)),
    )
