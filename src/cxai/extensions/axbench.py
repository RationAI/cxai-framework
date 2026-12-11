"""Appendix C extension of token-wise difference-in-means detection."""

from functools import partial

import torch
from torch import Tensor

from cxai.catalogue.channels import signed_field
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.model import relevance_from_attribution
from cxai.catalogue.spatial import (
    allocate_relevance,
    capped_sum,
    magnitude,
    spatial_max,
    spatial_sum,
)
from cxai.catalogue.tokens import bounded_token_localizator
from cxai.catalogue.vector import IntegratedGradients, ProbeReconstruction
from cxai.extensions import Adapter, Chosen, FromArchitecture, Principled
from cxai.extensions.from_localization import activation_from_localization
from cxai.inventory import Entry
from cxai.variants.axbench import AxBenchDiM


def extend_axbench(
    method: AxBenchDiM, *, calibration_states: Tensor, steps=16, enabled=True
):
    """Fit one affine decoder across tokens. Attribute the decoded logit from a zero field."""
    decoder = ProbeReconstruction.fit(method.probes, calibration_states)
    integrated = IntegratedGradients(lambda w: method.g(decoder.decode(w)), steps)
    phi = integrated.token_totals
    maximum = partial(spatial_max, dim=0)
    method.install_extension(
        Principled(
            target="f_A",
            E=decoder.encode,
            D=decoder.decode,
            sigma=activation_from_localization(torch.sigmoid, maximum),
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
        FromArchitecture(ell=bounded_token_localizator(method.native_maps)),
        {"alpha": Entry(maximum, "published")},
        Chosen(target="f_A", tau=magnitude),
        Adapter(
            target="f_A",
            phi=phi,
            ell_attr=OnInputs.after(
                signed_field, lambda x: integrated(method.representations(x))
            ),
            alpha_attr=partial(spatial_sum, dims=(0,)),
        ),
        enabled=enabled,
    )
