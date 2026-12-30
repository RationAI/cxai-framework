"""Constructions for models whose latent coordinates are concept blocks."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from cxai.catalogue.definitions import construction


@construction("identity-decoder", "ID", "Identity autoencoder")
def identity(w: Tensor) -> Tensor:
    """Retain the entire tuple of concept blocks."""
    return w


@construction("coordinate", "CP", "Coordinate probe")
def coordinate(z: Tensor, i: int) -> Tensor:
    """Select the i-th concept block on the last axis."""
    return z[..., i]


@construction("sigmoid", "SIG", "Sigmoid activation")
def sigmoid(v: Tensor, i: int) -> Tensor:
    """Read estimated concept presence from its logit."""
    return v.sigmoid()


@construction("affine-head", "AFF", "Affine prediction head")
@dataclass(frozen=True)
class AffineHead:
    """Evaluate the selected class logit on a vector of concept logits."""

    weight: Tensor
    bias: float

    @property
    def k(self):
        return len(self.weight)

    def __call__(self, w: Tensor) -> Tensor:
        return w @ self.weight + self.bias


@construction("lrp", "LRP", "Channel attribution by relevance propagation")
@dataclass(frozen=True)
class ChannelAttribution:
    """Propagate the selected logit to the layer, then sum each channel over space."""

    to_layer: Callable[[Tensor], Tensor]

    def __call__(self, w: Tensor) -> Tensor:
        return self.to_layer(w).sum(dim=(0, 1))


@construction("signed-sum", "SIGN", "Signed input contributions")
def signed_field(contributions: Tensor) -> Tensor:
    """Retain the signed contributions already indexed by input position and concept."""
    return contributions


def conditioned_maps(x: Tensor, layer_terms: Tensor, to_input: Callable) -> Tensor:
    """Keep one channel’s incoming relevance, propagate it and sum over RGB at each pixel."""
    fields = []
    for i in range(layer_terms.shape[-1]):
        masked = torch.zeros_like(layer_terms)
        masked[..., i] = layer_terms[..., i]
        fields.append(to_input(x, masked).sum(dim=-1))
    return torch.stack(fields, dim=-1)
