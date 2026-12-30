"""Local readouts and fitted concept detectors used by the reviewed variants."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor
from torch.nn.functional import interpolate

from .model import Layer
from .rules import focal_score


class Attributes(Layer):
    """Return all predicted attribute probabilities."""


@dataclass
class SigmoidGate:
    """Apply the shared affine scorer to a pair of concept embeddings."""

    weights: Tensor
    bias: float

    def __call__(self, v, i):
        return (v @ self.weights + self.bias).sigmoid()


class LastCoordinate:
    """Read the truth degree appended to an embedding."""

    def __call__(self, v, i):
        return v[-1]


@dataclass
class RuleGate:
    """Read gated literal truth and relevance for the selected class."""

    polarity: Callable
    relevance: Callable

    def __call__(self, w):
        return self.relevance(w)

    def predict(self, w):
        """Conjoin the gated literal truth degrees using the minimum."""
        return self.literals(w).min()

    def literals(self, w):
        """Collect gated truth degrees, one per literal."""
        p, b, q = w[-1], self.polarity(w), self(w)
        literal = torch.minimum(torch.maximum(1 - b, p), torch.maximum(1 - p, b))
        return torch.maximum(1 - q, literal)


def coefficient(w):
    """Read the multiplier in each (response, coefficient) block."""
    return w[1]


def block_terms(w):
    """Multiply each response by its own input-dependent coefficient."""
    return w.prod(dim=0)


def occurrence(v, i):
    """Read the strongest response over both spatial axes."""
    return v.amax(dim=(0, 1))


@dataclass
class PooledHead:
    """Add the weighted concept activations and one bias."""

    weight: Tensor
    bias: float = 0.0
    activation: ClassVar[Callable]

    @property
    def k(self):
        return len(self.weight)

    def pooled(self, w):
        return self.activation(w, None)

    def terms(self, w):
        return self.pooled(w) * self.weight

    def __call__(self, w):
        return self.terms(w).sum() + self.bias


@dataclass
class MaxHead(PooledHead):
    """Weight per-concept spatial maxima after optional suppression."""

    activation = staticmethod(occurrence)
    threshold: float = 0.0

    def pooled(self, w):
        v = super().pooled(w)
        return torch.where(v >= self.threshold, v, 0)


class FocalHead(PooledHead):
    """Fixed slot assignments give one effective weight per prototype on max minus mean."""

    activation = staticmethod(focal_score)


@dataclass
class ProbabilityHead:
    """Apply a fitted affine multiclass classifier and return its softmax distribution."""

    weights: Tensor
    bias: Tensor

    def __call__(self, z):
        return (z @ self.weights.T + self.bias).softmax(-1)


def resize(v, size, mode="bilinear"):
    """Interpolate a scalar field onto the input grid without rescaling its values."""
    return interpolate(v[None, None], size=size, mode=mode, align_corners=False)[0, 0]


def relative_display(v, size):
    """Bicubic patch alignment followed by within-image min–max normalization."""
    v = resize(v - v.min(), size, "bicubic")
    span = v.max() - v.min()
    return (v - v.min()) / torch.where(span > 0, span, 1)


@dataclass
class SegmentProbe:
    """Logistic readout of thresholded feature channels at each cell."""

    levels: Tensor
    weights: Tensor
    bias: Tensor

    def logits(self, z):
        return (z > self.levels).to(z) @ self.weights.T + self.bias

    def probe(self, z, i):
        return self.logits(z)[..., i].sigmoid()


def threshold_display(field, size, threshold):
    """Threshold after receptive-grid alignment."""
    return (resize(field, size) > threshold).to(field)


@dataclass
class KernelProbe:
    """Kernel SVM with signed dual coefficients and intercepts for each concept."""

    support: Tensor
    dual: Tensor
    bias: Tensor
    kernel: Callable

    def probe(self, z, i):
        return self.kernel(z, self.support[i]) @ self.dual[i] + self.bias[i]


def density_sensitivity(score_grad, density_grads):
    """Inner product of task-score and concept-density gradients."""
    return density_grads @ score_grad


def norm_map(v):
    """Return one Euclidean norm per position of a vector-valued component."""
    return v.norm(dim=-1)


def relative_norm(block, state, size):
    """Scale a block's cell norms by the largest full-state cell norm."""
    maximum = state.norm(dim=-1).max()
    scale = torch.where(maximum > 0, maximum, 1)
    return resize(norm_map(block) / scale, size)


def concept_cam(field, size):
    """Bilinearly align signed class-weighted cell values to the input image."""
    return resize(field, size)


def detector_cam(features, gradients, size):
    """Weight each feature channel by mean detector gradient and align the positive part."""
    cam = (features * gradients.mean((0, 1))).sum(-1).relu()
    aligned = resize(cam, size)
    peak = aligned.max()
    return aligned / torch.where(peak > 0, peak, 1)


def on_support(mask, value):
    """Place a concept score on each position in a specified support."""
    return mask * value


def component_terms(w, *, weight):
    """Apply the linear part of a head separately to each component vector."""
    return torch.einsum("...dk,d->...k", w, weight)


def response_weight_pairs(w):
    """Retain the response and local weight of each concept, with concepts on the last axis."""
    return w


def sum_products(pairs):
    """Sum the products of the paired responses and coefficients in additive SENN."""
    return block_terms(pairs).sum()


@dataclass(frozen=True)
class MixedHead:
    """Mix the two embeddings of each concept before classification."""

    sigma: Callable
    classifier: Callable

    def __call__(self, w):
        p = torch.stack([self.sigma(v, i) for i, v in enumerate(w.unbind(-1))])
        positive, negative = w.chunk(2, dim=0)
        return self.classifier((positive * p + negative * (1 - p)).T.reshape(-1))


@dataclass(frozen=True)
class ProjectedTerms:
    """Terms of the projected class direction, excluding its residual."""

    weights: Tensor

    def __call__(self, w):
        return w.mean((0, 1)) * self.weights
