"""Cluster probes and operations on their decoded predictions."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import one_hot

from cxai.catalogue.definitions import construction


@construction(
    "nearest",
    "NC",
    "Nearest-centre membership",
    latent=r"$\mathbb R^d$",
    representation=r"$H_k$",
    encoder=r"$\mathbf1\{j(z)=i\}$\newline $j(z)\in\arg\min_j\|z-\mathbf u_j\|_2$",
    decoder=r"$\sum_i v_i \mathbf u_i$",
)
@dataclass(frozen=True)
class NearestCentre:
    """Encode by one-hot Euclidean nearest-centre assignment. Ties take the first index."""

    centres: Tensor

    def __post_init__(self):
        if (
            self.centres.ndim != 2
            or not self.centres.numel()
            or not self.centres.isfinite().all()
        ):
            raise ValueError(
                "expected finite nonempty centres of shape (concepts, features)"
            )

    def __call__(self, z: Tensor) -> Tensor:
        if z.ndim == 0 or z.shape[-1] != self.centres.shape[1]:
            raise ValueError(
                "node state and centres must have the same feature dimension"
            )
        index = (z.unsqueeze(-2) - self.centres).square().sum(-1).argmin(-1)
        return one_hot(index, len(self.centres)).to(self.centres.dtype)

    def decode(self, w: Tensor) -> Tensor:
        """Synthesize the encoded centre when nearest-centre dictionary coding is selected."""
        return w @ self.centres

    def probe(self, z: Tensor, i: int) -> Tensor:
        return self(z)[..., i]


@construction(
    "occlude",
    "OCC",
    "Concept occlusion",
    representation=r"$\subseteq\prod_j\mathcal V_j$",
    range=r"$\mathbb R$",
    expression=r"$\gamma(v)-\gamma(v^{I\setminus\{i\}})$",
)
@dataclass(frozen=True)
class Occlusion:
    """Replace each block by the reference in turn and return the resulting decrease in score."""

    score: Callable | None = None
    reference: float = 0.0

    def bind(self, score):
        return Occlusion(score, self.reference)

    def __call__(self, w: Tensor) -> Tensor:
        if self.score is None:
            raise ValueError("bind occlusion to a score first")
        total = self.score(w)
        terms = []
        for i in range(w.shape[-1]):
            changed = w.clone()
            changed[..., i] = self.reference
            terms.append(total - self.score(changed))
        return torch.stack(terms)


@construction(
    "support-scores",
    "SUPP",
    "Allocation on a singleton support",
    expression=r"$a_i\,\mathbf 1\{\omega=\omega_*\}$ with $\omega_*$ the last node in localization order",
)
def designated_support(ordered_states: Tensor, terms: Tensor) -> Tensor:
    """Place each concept term on the designated (last) node in localization order."""
    field = terms.new_zeros((len(ordered_states), len(terms)))
    field[-1] = terms
    return field
