"""Local readouts and fitted concept detectors used by the reviewed variants."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import interpolate

from .cluster import designated_support
from .definitions import construction, realization
from .model import Layer
from .spatial import MeanContribution, mask
from .tokens import class_terms
from .vector import Suffix


@construction("attribute-extractor", "ATTR", "Predicted attributes")
class Attributes(Layer):
    """Return all predicted attribute probabilities."""


@construction("sigmoid-gate", "GATE", "Shared sigmoid gate")
@dataclass
class SigmoidGate:
    """Apply the shared affine scorer to a pair of concept embeddings."""

    weights: Tensor
    bias: float

    def __call__(self, v, i):
        return (v @ self.weights + self.bias).sigmoid()


@construction("stored-presence", "PRES", "Stored truth degree")
class LastCoordinate:
    """Read the truth degree appended to an embedding."""

    def __call__(self, v, i):
        return v[-1]


@construction("dcr-gate", "RG", "Class-specific relevance gate")
@dataclass
class RuleGate:
    """Read gated literal truth and relevance for the selected class."""

    polarity: Callable
    relevance: Callable

    def __call__(self, w):
        return self.relevance(w)

    @realization(Suffix)
    def predict(self, w):
        """Conjoin the gated literal truth degrees using the minimum."""
        return self.literals(w).min()

    @construction("rule-relevance", "DCR", "Gated literal truth")
    def literals(self, w):
        """Collect gated truth degrees, one per literal."""
        p, b, q = w[-1], self.polarity(w), self(w)
        literal = torch.minimum(torch.maximum(1 - b, p), torch.maximum(1 - p, b))
        return torch.maximum(1 - q, literal)


@construction("class-coefficient", "COEF", "Input-dependent class coefficient")
def coefficient(w):
    """Read the multiplier in each (response, coefficient) block."""
    return w[1]


@realization(class_terms)
def block_terms(w):
    """Multiply each response by its own input-dependent coefficient."""
    return w.prod(dim=0)


@construction("max-pooled-head", "MP", "Maximum-pooled class head")
@dataclass
class MaxHead:
    """Weight per-concept spatial maxima after optional suppression."""

    weight: Tensor
    bias: float = 0.0
    threshold: float = 0.0

    @property
    def k(self):
        return len(self.weight)

    def pooled(self, w):
        v = w.amax(dim=(0, 1))
        return torch.where(v >= self.threshold, v, 0)

    @realization(class_terms)
    def terms(self, w):
        return self.pooled(w) * self.weight

    def __call__(self, w):
        return self.terms(w).sum() + self.bias


@construction("focal-head", "FOC", "Focal similarity class head")
class FocalHead(MaxHead):
    """Fixed slot assignments give one effective weight per prototype on max minus mean."""

    def pooled(self, w):
        return w.amax(dim=(0, 1)) - w.mean(dim=(0, 1))


@construction("probability-head", "PAFF", "Probability head")
@dataclass
class ProbabilityHead:
    """Apply a fitted affine multiclass classifier and return its softmax distribution."""

    weights: Tensor
    bias: Tensor

    def __call__(self, z):
        return (z @ self.weights.T + self.bias).softmax(-1)


@construction("occurrence", "MAX", "Maximum occurrence")
def occurrence(v, i):
    """Read the strongest bounded patch response."""
    return v.max()


def resize(v, size, mode="bilinear"):
    return interpolate(v[None, None], size=size, mode=mode, align_corners=False)[0, 0]


@construction("interpolation", "INT", "Interpolated response")
def relative_display(v, size):
    """Bicubic patch alignment followed by within-image min–max normalization."""
    v = resize(v - v.min(), size, "bicubic")
    span = v.max() - v.min()
    return (v - v.min()) / torch.where(span > 0, span, 1)


@construction("segment-probe", "SEG", "Thresholded channel segmentation probe")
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


@realization(mask)
def threshold_display(field, size, threshold):
    """Threshold after receptive-grid alignment."""
    return (resize(field, size) > threshold).to(field)


@construction("kernel-score", "KER", "Kernel decision score")
@dataclass
class KernelProbe:
    """Kernel SVM with signed dual coefficients and intercepts for each concept."""

    support: Tensor
    dual: Tensor
    bias: Tensor
    kernel: Callable

    def probe(self, z, i):
        return self.kernel(z, self.support[i]) @ self.dual[i] + self.bias[i]


@construction("density-sensitivity", "SENS", "Concept-density sensitivity")
def density_sensitivity(score_grad, density_grads):
    """Inner product of task-score and concept-density gradients."""
    return density_grads @ score_grad


@construction("norm-map", "NORM", "Component magnitude field")
def norm_map(v):
    """Return one Euclidean norm per position of a vector-valued component."""
    return v.norm(dim=-1)


@construction("concept-cam", "CAM", "Concept-weighted class field")
def concept_cam(field, size):
    """Bilinearly align signed class-weighted cell values to the input image."""
    return resize(field, size)


@construction("detector-gradcam", "GCAM", "Detector Grad-CAM")
def detector_cam(features, gradients, size):
    """Weight each feature channel by mean detector gradient and align the positive part."""
    cam = (features * gradients.mean((0, 1))).sum(-1).relu()
    aligned = resize(cam, size)
    peak = aligned.max()
    return aligned / torch.where(peak > 0, peak, 1)


@realization(designated_support)
def on_support(mask, value):
    """Place a concept score on each position in a specified support."""
    return mask * value


@realization(class_terms)
def component_terms(w, *, weight):
    """Apply the linear part of a head separately to each component vector."""
    return torch.einsum("...dk,d->...k", w, weight)


@realization(MeanContribution)
@dataclass(frozen=True)
class ComponentMeans:
    """Average each class-weighted component over the spatial grid."""

    weight: Tensor

    def __call__(self, w):
        return component_terms(w, weight=self.weight).mean((0, 1))


@construction("paired-contribution", "PAIR", "Response and coefficient")
def response_weight_pairs(w):
    """Retain the response and local weight of each concept, with concepts on the last axis."""
    return w


@construction("recovery-product", "SP", "Sum of products")
def sum_products(pairs):
    """Sum the products of the paired responses and coefficients in additive SENN."""
    return block_terms(pairs).sum()
