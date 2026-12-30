"""Common readouts for ordered input positions."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .contracts import InjectiveActivation


class IdentityReadout(InjectiveActivation):
    """Report a coordinate on its native scale."""

    def __call__(self, v: Tensor, i: int) -> Tensor:
        return v


identity_readout = IdentityReadout()


def position_response(field: Tensor, i: int) -> Tensor:
    """Read the response of concept i at each input position in signal order."""
    return field[:, i]


def last(field: Tensor) -> Tensor:
    """Read the final position, such as the last token or the designated node in signal order."""
    return field[-1]


def replicate(field, size):
    """Replicate latent cells onto the input grid with nearest-cell assignment."""
    h, w = size
    rows = torch.arange(h, device=field.device) * field.shape[0] // h
    cols = torch.arange(w, device=field.device) * field.shape[1] // w
    return field[rows[:, None], cols]


@dataclass(frozen=True)
class FinalState:
    """Select the final vector from a sequence of states."""

    states: Callable

    def __call__(self, x):
        return last(self.states(x))


@dataclass(frozen=True)
class CoordinateHistory:
    """Report one coordinate of the same state sequence at every position."""

    states: Callable

    def __call__(self, x, i):
        return position_response(self.states(x), i)
