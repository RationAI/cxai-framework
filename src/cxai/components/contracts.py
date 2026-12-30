"""Mathematical contracts shared by components and checks.

These are promises made by implementations. A numerical test on a sample
cannot establish that a function is affine or that reconstruction is exact.
"""

from abc import ABC, abstractmethod

import torch
from torch import Tensor


class AffineScore(ABC):
    """Apply a fixed linear functional and add a scalar bias.

    The weight is also the effective linear functional on a constant
    feature field, including for a head that averages over positions.
    """

    weight: Tensor
    bias: float

    def pool(self, state):
        """Reduce positions before applying the weight, leaving vectors unchanged."""
        return state

    @abstractmethod
    def __call__(self, state): ...


class AffineDecoder(ABC):
    """Decode by an affine map, with offset equal to the decoded zero.

    Linear decoders have zero offset. An affine decoder supplies the constant
    feature vector added at each position. The encoder may be nonlinear.
    A positionwise decoder can implement pullback(weight) to return its
    transposed linear map applied to the score weight without differentiation.
    """

    @abstractmethod
    def decode(self, representation): ...

    def score_offset(self, weight):
        """Contribution of the translation to the induced score at zero."""
        offset = getattr(self, "offset", None)
        return 0 if offset is None else (torch.zeros_like(weight) + offset) @ weight


class ExactAutoencoder(ABC):
    """The paired decoder is a left inverse of the encoder."""

    @abstractmethod
    def encode(self, state): ...

    @abstractmethod
    def decode(self, representation): ...


class LinearDecoder(AffineDecoder):
    """The decoder acts positionwise and maps zero to zero."""


class InjectiveActivation(ABC):
    """The activation uniquely determines its input block, in exact arithmetic."""

    @abstractmethod
    def __call__(self, value, index): ...
