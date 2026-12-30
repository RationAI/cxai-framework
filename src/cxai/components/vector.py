"""Constructions on a vector-valued latent state or concept representation."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
from torch import Tensor

from cxai.components.model import reference_sum_at

from .contracts import AffineDecoder


@dataclass(frozen=True)
class Suffix:
    """Run the remaining part of the model on a latent state.

    The head can be any callable. No linearity assumption is made.
    """

    head: Callable[[Tensor], Tensor]

    def __call__(self, z: Tensor) -> Tensor:
        return self.head(z)


class AffineProbes:
    """Measure signed distances to affine concept separators.

    Each row points toward the positive examples. The normal and intercept
    are divided by the same norm, so rescaling a row by a positive factor
    leaves its distance unchanged.
    """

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


def positive_sensitivity(s: Tensor) -> Tensor:
    """Test whether the original logit increases along each oriented concept direction."""
    return (s > 0).to(s.dtype)


@dataclass(frozen=True)
class ProbeReconstruction(AffineDecoder):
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

    @property
    def offset(self):
        return self.coefficients[-1]

    def decode(self, w: Tensor) -> Tensor:
        return w @ self.coefficients[:-1] + self.coefficients[-1]

    def pullback(self, weight):
        return self.coefficients[:-1] @ weight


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
