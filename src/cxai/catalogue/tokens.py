"""Constructions on variable-length token sequences. The first axis indexes tokens."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from cxai.catalogue.definitions import OnInputs, construction, realization
from cxai.catalogue.positions import position_response
from cxai.catalogue.spatial import magnitude


@construction(
    "complete",
    "REF",
    "Fixed auxiliary reference",
    expression=r"$E(v,u)=v,\quad D(v)=(v,u^0)$",
)
@dataclass(frozen=True)
class FixedAuxiliary:
    """Keep the named coordinates and fill the auxiliary branch with a fixed reference."""

    k: int
    reference: Tensor

    def encode(self, z: Tensor) -> Tensor:
        return z[: self.k]

    def decode(self, w: Tensor) -> Tensor:
        return torch.cat((w, self.reference))


@construction(
    "class-term",
    "TERM",
    "Affine class contribution",
    representation=r"$\subseteq\prod_j\mathcal V_j$",
    range=r"$\mathbb R$",
    expression=r"$t_i(v_i)$",
)
def class_terms(w: Tensor, *, weights: Tensor) -> Tensor:
    """Multiply each named response by its weight in the selected vocabulary row."""
    return w * weights


@construction(
    "replacement-relevance",
    "REP",
    "Change under latent replacement",
    range=r"Any set",
    assumptions=r"Any model",
    expression=r"$\delta(f(x),g(T_i(h(x))))$",
)
def replacement_relevance(z: Tensor, *, k: int, head: Callable) -> Tensor:
    """Zero each named coordinate with the auxiliary state held at its observed value.
    Read each logit change with the bounded magnitude rule.
    """
    alternatives = z.repeat(k, 1)
    alternatives[:, :k].fill_diagonal_(0)
    return magnitude(head(z) - torch.stack([head(other) for other in alternatives]))


@construction(
    "scale-concept",
    "SCALE",
    "Allocation over a token response",
    expression=r"$a_i w_{ti}/\sum_s w_{si}$ for nonnegative weights of positive mass. Zero mass requires $a_i=0$ and gives a zero map.",
)
def scale_tokens(weights: Tensor, target: Tensor) -> Tensor:
    """Distribute each signed or bounded target in proportion to its nonnegative token weights."""
    mass = weights.sum(dim=0)
    if (weights < 0).any() or ((mass == 0) & (target != 0)).any():
        raise ValueError("nonzero target requires positive token allocation mass")
    return weights * (target / torch.where(mass > 0, mass, 1))


def minmax_scores(scores: Tensor) -> Tensor:
    """Min–max normalization per concept on the supplied evaluation cohort."""
    if scores.ndim != 2 or not scores.shape[0]:
        raise ValueError("expected nonempty sample × concept scores")
    low, high = scores.aminmax(dim=0)
    if (high == low).any():
        raise ValueError("constant cohort scores have no min–max range")
    return (scores - low) / (high - low)


def bounded_token_localizator(native_maps: Callable):
    """Apply the same sigmoid display to every native token response."""
    return OnInputs(position_response, lambda x, i: (native_maps(x).sigmoid(), i))


@realization(class_terms)
def absolute_terms(terms):
    """Report the magnitude of signed class terms as native relevance."""
    return terms.abs()
