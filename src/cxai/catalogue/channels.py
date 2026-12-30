"""Constructions for models whose latent coordinates are concept blocks."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from cxai.catalogue.definitions import construction


@construction(
    "identity-decoder",
    "ID",
    "Identity autoencoder",
    latent=r"$\mathcal V$",
    representation=r"$\subseteq\prod_i\mathcal V_i$",
    encoder=r"$z_i$",
    decoder=r"$v$",
)
def identity(w: Tensor) -> Tensor:
    """Retain the entire tuple of concept blocks."""
    return w


@construction(
    "coordinate",
    "CP",
    "Coordinate probe",
    domain=r"$T\times\mathcal U$",
    codomain=r"$\mathcal V_i$",
    expression=r"$v_i$ for $z=(v,u)$",
)
def coordinate(z: Tensor, i: int) -> Tensor:
    """Select the i-th concept block on the last axis."""
    return z[..., i]


@construction(
    "sigmoid",
    "SIG",
    "Sigmoid activation",
    domain=r"$\mathbb R$",
    expression=r"$(1+\exp(-v_i))^{-1}$",
)
def sigmoid(v: Tensor, i: int) -> Tensor:
    """Read estimated concept presence from its logit."""
    return v.sigmoid()


@construction(
    "affine-head",
    "AFF",
    "Affine prediction head",
    expression=r"$g=a$ for $\mathcal Z=T$",
)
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


@construction(
    "lrp",
    "LRP",
    "Channel attribution by relevance propagation",
    representation=r"$\subseteq\prod_j\mathcal V_j$\newline $\mathcal V_j\subseteq\mathbb R^{m_j}$",
    range=r"$\mathbb R$",
    expression=r"$\sum_{\ell=1}^{m_i}R^{(0)}_{i\ell}(v)$\newline $\displaystyle R_\ell=\sum_j\frac{a_\ell u_{\ell j}R'_j}{z_j+\epsilon\operatorname{sgn}_+(z_j)}$",
)
@dataclass(frozen=True)
class ChannelAttribution:
    """Propagate the selected logit to the layer, then sum each channel over space."""

    to_layer: Callable[[Tensor], Tensor]

    def __call__(self, w: Tensor) -> Tensor:
        return self.to_layer(w).sum(dim=(0, 1))


@construction(
    "signed-sum",
    "SIGN",
    "Signed input contributions",
    range=r"$\mathbb R$",
    expression=r"$b_i(\omega)$",
)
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
