"""Constructions on a vector-valued latent state or concept representation."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
from torch import Tensor

from cxai.catalogue.definitions import construction
from cxai.catalogue.model import reference_sum_at


@construction(
    "suffix-head",
    "SUF",
    "Model suffix",
    expression=r"$g=S_\ell$",
)
@dataclass(frozen=True)
class Suffix:
    """Evaluate the original model from the selected latent state to its selected score."""

    head: Callable[[Tensor], Tensor]

    def __call__(self, z: Tensor) -> Tensor:
        return self.head(z)


@construction(
    "decision",
    "AFF",
    "Affine decision score",
    domain=r"$\mathbb R^d$",
    codomain=r"$\mathbb R$",
    expression=r"$\langle\mathbf u_i,z\rangle+b_i$",
)
class AffineProbes:
    """Return signed distances to concept separators oriented toward the positive examples."""

    def __init__(self, normals: Tensor, intercepts: Tensor):
        if (
            normals.ndim != 2
            or not normals.numel()
            or intercepts.shape != normals.shape[:1]
        ):
            raise ValueError("expected k nonempty normals and k intercepts")
        lengths = normals.norm(dim=1)
        if not (
            torch.isfinite(normals).all()
            and torch.isfinite(intercepts).all()
            and (lengths > 0).all()
        ):
            raise ValueError("expected finite separators with nonzero normals")
        self.normals = normals
        self.intercepts = intercepts
        self.directions = normals / lengths[:, None]
        self.offsets = intercepts / lengths

    @property
    def k(self):
        return len(self.directions)

    def __call__(self, z: Tensor) -> Tensor:
        return z @ self.directions.T + self.offsets

    def probe(self, z: Tensor, i: int) -> Tensor:
        return z @ self.directions[i] + self.offsets[i]


@construction(
    "indicator",
    "THR",
    "Strict positive decision",
    domain=r"$\mathbb R$",
    expression=r"$\mathbf 1\{v_i>\theta\}$",
)
def positive_decision(v: Tensor, i: int) -> Tensor:
    """Read presence when the signed separator distance is strictly positive."""
    return (v > 0).to(v.dtype)


def score_gradient(score: Callable, z: Tensor) -> Tensor:
    """Differentiate one scalar score with respect to a detached evaluation point."""
    with torch.inference_mode(False), torch.enable_grad():
        point = z.detach().clone().requires_grad_()
        value = score(point)
        if value.ndim != 0:
            raise ValueError("expected a scalar score")
        if value.requires_grad:
            (gradient,) = torch.autograd.grad(value, point, allow_unused=True)
            if gradient is not None:
                return gradient
        return torch.zeros_like(point)


@construction(
    "positive-sensitivity",
    "POS",
    "Positive directional sensitivity",
    range=r"$\mathbb R$",
    assumptions=r"$g$ and $p_i$ differentiable",
    expression=r"$\mathbf1\{r_i^\ddagger(x)>0\}$",
)
def positive_sensitivity(s: Tensor) -> Tensor:
    """Test whether the original logit increases along each oriented concept direction."""
    return (s > 0).to(s.dtype)


@construction(
    "fitted-decoder",
    "LS",
    "Least-squares reconstruction from probes",
    expression=r"$D(v)=[v^\top,1]\,[V,\mathbf 1]^\dagger Z$ for row-stacked calibration data",
)
@dataclass(frozen=True)
class ProbeReconstruction:
    """Keep the probe bank fixed and fit the minimum-norm affine decoder on calibration states."""

    probes: Callable
    coefficients: Tensor

    @classmethod
    def fit(cls, encode: Callable, states: Tensor):
        if states.ndim != 2 or not states.numel():
            raise ValueError("expected a nonempty matrix of calibration states")
        w = torch.stack([encode(z) for z in states])
        design = torch.cat((w, torch.ones_like(w[:, :1])), dim=1)
        return cls(encode, torch.linalg.pinv(design) @ states)

    def encode(self, z: Tensor) -> Tensor:
        return self.probes(z)

    def decode(self, w: Tensor) -> Tensor:
        return w @ self.coefficients[:-1] + self.coefficients[-1]


@construction(
    "ig",
    "IG",
    "Integrated gradients",
    representation=r"$\subseteq\prod_j\mathcal V_j$\newline $\mathcal V_j\subseteq\mathbb R^{m_j}$",
    range=r"$\mathbb R$",
    expression=r"$\displaystyle\int_0^1\langle\nabla_i\gamma(v(t)),v_i-v_i^0\rangle\,dt$\newline $v(t)=v^0+t(v-v^0)$",
)
@dataclass(frozen=True)
class IntegratedGradients:
    """Integrate gradients along the straight path from the reference by Gauss–Legendre quadrature."""

    score: Callable
    steps: int = 16
    reference: float | Tensor = 0.0

    def __post_init__(self):
        if self.steps < 1:
            raise ValueError("expected at least one integration step")

    @cached_property
    def _quadrature(self):
        nodes, weights = np.polynomial.legendre.leggauss(self.steps)
        return tuple(zip((nodes + 1) / 2, weights / 2))

    def __call__(self, w: Tensor) -> Tensor:
        delta = w - self.reference
        integral = torch.zeros_like(w)
        for t, weight in self._quadrature:
            gradient = score_gradient(self.score, self.reference + t * delta)
            integral = integral + weight * gradient
        return delta * integral

    def recovery_like(self, example: Tensor):
        """RS uses the same path origin as IG, with the shape of the configured target."""
        reference = torch.zeros_like(example) + self.reference
        return reference_sum_at(self.score, reference)

    def token_totals(self, w: Tensor) -> Tensor:
        """Sum token contributions for each concept."""
        return self(w).sum(dim=0)
