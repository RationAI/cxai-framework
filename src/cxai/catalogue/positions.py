"""Common readouts for ordered input positions."""

import torch
from torch import Tensor

from cxai.catalogue.definitions import construction, realization


@construction(
    "identity-presence",
    "ID",
    "Identity readout",
    domain=r"$[0,1]$",
    expression=r"$v_i$",
)
def identity_readout(v: Tensor, i: int) -> Tensor:
    """Report a coordinate on its native scale."""
    return v


@construction(
    "replicate",
    "REP",
    "Response on the native position grid",
    expression=r"$b_i(x)(U_x(\omega))$",
)
def position_response(field: Tensor, i: int) -> Tensor:
    """Read the response of concept i at each input position in signal order."""
    return field[:, i]


@construction(
    "spatial-last",
    "LAST",
    "Final position response",
    domain=r"$T^\Omega$",
    range=r"$T$",
    expression=r"$m(\omega_{\rm last})$",
)
def last(field: Tensor) -> Tensor:
    """Read the final position, such as the last token or the designated node in signal order."""
    return field[-1]


@realization(position_response)
def replicate(field, size):
    """Replicate latent cells onto the input grid with nearest-cell assignment."""
    h, w = size
    rows = torch.arange(h, device=field.device) * field.shape[0] // h
    cols = torch.arange(w, device=field.device) * field.shape[1] // w
    return field[rows[:, None], cols]
