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


@construction(
    "attribute-extractor",
    "ATTR",
    "Predicted attributes",
    expression=r"$h(x)=(p_1(x),\ldots,p_k(x))$",
)
class Attributes(Layer):
    """Return all predicted attribute probabilities."""


@construction(
    "sigmoid-gate",
    "GATE",
    "Shared sigmoid gate",
    domain=r"$\mathbb R^{2m}$",
    expression=r"$\sigma_{\rm sig}(a(v_i))$ for affine $a$",
)
@dataclass
class SigmoidGate:
    """Apply the shared affine scorer to a pair of concept embeddings."""

    weights: Tensor
    bias: float

    def __call__(self, v, i):
        return (v @ self.weights + self.bias).sigmoid()


@construction(
    "stored-presence",
    "PRES",
    "Stored truth degree",
    domain=r"$\mathcal U\times[0,1]$",
    expression=r"$p$ for $v_i=(u,p)$",
)
class LastCoordinate:
    """Read the truth degree appended to an embedding."""

    def __call__(self, v, i):
        return v[-1]


@construction(
    "dcr-gate",
    "RG",
    "Class-specific relevance gate",
    range=r"$[0,1]$",
    assumptions=r"Rule score",
    expression=r"$q_i(C(x))$",
)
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

    @construction(
        "rule-relevance",
        "DCR",
        "Gated literal truth",
        representation=r"$(\mathbb R^m\times[0,1])^k$",
        range=r"$[0,1]$",
        expression=r"$t_i(v)=\max\{1-q_i(v),\delta_i\}$",
    )
    def literals(self, w):
        """Collect gated truth degrees, one per literal."""
        p, b, q = w[-1], self.polarity(w), self(w)
        literal = torch.minimum(torch.maximum(1 - b, p), torch.maximum(1 - p, b))
        return torch.maximum(1 - q, literal)


@construction(
    "class-coefficient",
    "COEF",
    "Input-dependent class coefficient",
    expression=r"$\beta_i$ for $v_i=(p_i,\beta_i)$",
)
def coefficient(w):
    """Read the multiplier in each (response, coefficient) block."""
    return w[1]


@realization(class_terms)
def block_terms(w):
    """Multiply each response by its own input-dependent coefficient."""
    return w.prod(dim=0)


@construction(
    "max-pooled-head",
    "MP",
    "Maximum-pooled class head",
    expression=r"$g(z)=a((m_i(\max_{s\in G}z_i(s)))_i)$",
)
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


@construction(
    "focal-head",
    "FOC",
    "Focal similarity class head",
    expression=r"$g(z)=a((\max_{s\in G}z_i(s)-|G|^{-1}\sum_{s\in G}z_i(s))_i)$",
)
class FocalHead(MaxHead):
    """Fixed slot assignments give one effective weight per prototype on max minus mean."""

    def pooled(self, w):
        return w.amax(dim=(0, 1)) - w.mean(dim=(0, 1))


@construction(
    "probability-head",
    "PAFF",
    "Probability head",
    expression=r"$g=S\circ a$ for $\mathcal Z=T$",
)
@dataclass
class ProbabilityHead:
    """Apply a fitted affine multiclass classifier and return its softmax distribution."""

    weights: Tensor
    bias: Tensor

    def __call__(self, z):
        return (z @ self.weights.T + self.bias).softmax(-1)


@construction(
    "occurrence",
    "MAX",
    "Maximum occurrence",
    domain=r"$[0,1]^G$",
    expression=r"$\max_{s\in G}v_i(s)$",
)
def occurrence(v, i):
    """Read the strongest bounded patch response."""
    return v.max()


def resize(v, size, mode="bilinear"):
    return interpolate(v[None, None], size=size, mode=mode, align_corners=False)[0, 0]


@construction(
    "interpolation",
    "INT",
    "Interpolated response",
    expression=r"$\psi_{i,x}(I_x(b_i(x))(\omega))$",
)
def relative_display(v, size):
    """Bicubic patch alignment followed by within-image min–max normalization."""
    v = resize(v - v.min(), size, "bicubic")
    span = v.max() - v.min()
    return (v - v.min()) / torch.where(span > 0, span, 1)


@construction(
    "segment-probe",
    "SEG",
    "Thresholded channel segmentation probe",
    domain=r"$(\mathbb R^d)^G$",
    codomain=r"$[0,1]^G$",
    expression=r"$\sigma_{\rm sig}\circ(\sum_j\beta_j B_j(z))$",
)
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


@construction(
    "kernel-score",
    "KER",
    "Kernel decision score",
    domain=r"$\mathcal Z$",
    codomain=r"$\mathbb R$",
    expression=r"$b+\sum_j a_jK(z_j,z)$",
)
@dataclass
class KernelProbe:
    """Kernel SVM with signed dual coefficients and intercepts for each concept."""

    support: Tensor
    dual: Tensor
    bias: Tensor
    kernel: Callable

    def probe(self, z, i):
        return self.kernel(z, self.support[i]) @ self.dual[i] + self.bias[i]


@construction(
    "density-sensitivity",
    "SENS",
    "Concept-density sensitivity",
    range=r"$\mathbb R$",
    assumptions=r"$g$ and $p_i$ differentiable",
    expression=r"$r_i^\ddagger(x)=\langle\nabla g(h(x)),\nabla p_i(h(x))\rangle$",
)
def density_sensitivity(score_grad, density_grads):
    """Inner product of task-score and concept-density gradients."""
    return density_grads @ score_grad


@construction(
    "norm-map",
    "NORM",
    "Component magnitude field",
    expression=r"$\psi_{i,x}(I_x(n_i)(\omega))$",
)
def norm_map(v):
    """Return one Euclidean norm per position of a vector-valued component."""
    return v.norm(dim=-1)


@construction(
    "concept-cam",
    "CAM",
    "Concept-weighted class field",
    range=r"$\mathbb R$",
    expression=r"$I_x(t_i\circ v_i)(\omega)$",
)
def concept_cam(field, size):
    """Bilinearly align signed class-weighted cell values to the input image."""
    return resize(field, size)


@construction(
    "detector-gradcam",
    "GCAM",
    "Detector Grad-CAM",
    expression=r"$\psi_{i,x}(I_x(b_i)(\omega))$",
)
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


@construction(
    "paired-contribution",
    "PAIR",
    "Response and coefficient",
    representation=r"$(\mathbb R^2)^k$",
    range=r"$\mathbb R^2$",
    expression=r"$(p_i,\beta_i)$ for $v_i=(p_i,\beta_i)$",
)
def response_weight_pairs(w):
    """Retain the response and local weight of each concept, with concepts on the last axis."""
    return w


@construction(
    "recovery-product",
    "SP",
    "Sum of products",
    attribution=r"$\mathbb R^2$",
    range=r"$\mathbb R$",
    expression=r"$\sum_i p_i \beta_i$",
)
def sum_products(pairs):
    """Sum the products of the paired responses and coefficients in additive SENN."""
    return block_terms(pairs).sum()
