"""Common readouts for ordered input positions."""

from torch import Tensor

from cxai.catalogue.definitions import construction


@construction("identity-presence", "ID", "Identity readout")
def identity_readout(v: Tensor, i: int) -> Tensor:
    """Report a coordinate on its native scale."""
    return v


@construction("replicate", "REP", "Response on the native position grid")
def position_response(field: Tensor, i: int) -> Tensor:
    """Read the response of concept i at each input position in signal order."""
    return field[:, i]


@construction("spatial-last", "LAST", "Final position response")
def last(field: Tensor) -> Tensor:
    """Read the final position, such as the last token or the designated node in signal order."""
    return field[-1]
