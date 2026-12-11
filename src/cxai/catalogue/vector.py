"""Constructions on a vector-valued latent state or concept representation."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from cxai.catalogue.definitions import construction


@construction("suffix-head", "SUF", "Model suffix")
@dataclass(frozen=True)
class Suffix:
    """Evaluate the original model from the selected latent state to its selected score."""

    head: Callable[[Tensor], Tensor]

    def __call__(self, z: Tensor) -> Tensor:
        return self.head(z)


@construction("decision", "AFF", "Affine decision score")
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
        self.directions = normals / lengths[:, None]
        self.offsets = intercepts / lengths

    def __call__(self, z: Tensor) -> Tensor:
        return z @ self.directions.T + self.offsets

    def probe(self, z: Tensor, i: int) -> Tensor:
        return z @ self.directions[i] + self.offsets[i]


@construction("indicator", "THR", "Strict positive decision")
def positive_decision(v: Tensor, i: int) -> Tensor:
    """Read presence when the signed separator distance is strictly positive."""
    return (v > 0).to(v.dtype)


def score_gradient(score: Callable, z: Tensor) -> Tensor:
    """Differentiate one scalar score with respect to a detached evaluation point."""
    with torch.enable_grad():
        point = z.detach().requires_grad_()
        value = score(point)
        if value.ndim != 0:
            raise ValueError("expected a scalar score")
        if value.requires_grad:
            (gradient,) = torch.autograd.grad(value, point, allow_unused=True)
            if gradient is not None:
                return gradient
        return torch.zeros_like(point)


@construction("positive-sensitivity", "POS", "Positive directional sensitivity")
def positive_sensitivity(s: Tensor) -> Tensor:
    """Test whether the original logit increases along each oriented concept direction."""
    return (s > 0).to(s.dtype)


@construction("fitted-decoder", "LS", "Least-squares reconstruction from probes")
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


@construction("ig", "IG", "Integrated gradients")
@dataclass(frozen=True)
class IntegratedGradients:
    """Integrate gradients along the straight path from the reference by midpoint quadrature."""

    score: Callable
    steps: int = 16
    reference: float | Tensor = 0.0

    def __post_init__(self):
        if self.steps < 1:
            raise ValueError("expected at least one integration step")

    def __call__(self, w: Tensor) -> Tensor:
        delta = w - self.reference
        gradients = [
            score_gradient(
                self.score, self.reference + delta * ((i + 0.5) / self.steps)
            )
            for i in range(self.steps)
        ]
        return delta * torch.stack(gradients).mean(0)

    def token_totals(self, w: Tensor) -> Tensor:
        """Sum token contributions for each concept."""
        return self(w).sum(dim=0)
