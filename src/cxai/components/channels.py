"""Constructions for models whose latent coordinates are concept blocks."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .contracts import AffineScore, InjectiveActivation


def identity(w: Tensor) -> Tensor:
    """Retain the entire tuple of concept blocks."""
    return w


def coordinate(z: Tensor, i: int) -> Tensor:
    """Select the i-th concept block on the last axis."""
    return z[..., i]


class Sigmoid(InjectiveActivation):
    """Read estimated concept presence from its logit."""

    def __call__(self, v: Tensor, i: int) -> Tensor:
        return v.sigmoid()


sigmoid = Sigmoid()


@dataclass(frozen=True)
class AffineHead(AffineScore):
    """Evaluate the selected class logit on a vector of concept logits."""

    weight: Tensor
    bias: float

    @property
    def k(self):
        return len(self.weight)

    def __call__(self, w: Tensor) -> Tensor:
        return self.pool(w) @ self.weight + self.bias


@dataclass(frozen=True)
class ChannelAttribution:
    """Propagate the selected logit to the layer, then sum each channel over space."""

    to_layer: Callable[[Tensor], Tensor]

    def __call__(self, w: Tensor) -> Tensor:
        return self.to_layer(w).sum(dim=(0, 1))


def signed_field(contributions: Tensor) -> Tensor:
    """Retain the signed contributions already indexed by input position and concept."""
    return contributions


@dataclass(frozen=True)
class ChannelMap:
    """Propagate a single channel to input pixels. Its sum requires conservation."""

    layer: Callable
    propagate: Callable

    def __call__(self, x, i):
        layer = self.layer(x)
        seed = layer.new_zeros(layer.shape)
        seed[..., i] = layer[..., i]
        return self.propagate(x, seed).sum(-1)


def conditioned_maps(x: Tensor, layer_terms: Tensor, to_input: Callable) -> Tensor:
    """Keep one channel’s incoming relevance, propagate it and sum over RGB at each pixel."""
    fields = []
    for i in range(layer_terms.shape[-1]):
        masked = torch.zeros_like(layer_terms)
        masked[..., i] = layer_terms[..., i]
        fields.append(to_input(x, masked).sum(dim=-1))
    return torch.stack(fields, dim=-1)
