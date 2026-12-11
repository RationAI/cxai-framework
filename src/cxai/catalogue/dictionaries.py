"""Fixed fitted encoders and decoders. Features occupy the final axis."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .definitions import construction, realization


@construction("change-coordinates", "LIN", "Dictionary change of coordinates")
class LinearDictionary:
    """Minimum-norm coefficients of a synthesis dictionary with row atoms."""

    def __init__(self, atoms: Tensor, offset=0):
        self.atoms, self.offset = atoms, offset
        self.analysis = torch.linalg.pinv(atoms)

    def encode(self, z):
        return (z - self.offset) @ self.analysis

    def decode(self, w):
        return w @ self.atoms + self.offset

    def probe(self, z, i):
        return self.encode(z)[..., i]


@construction("left-inverse-ae", "LEFT", "Left inverse of an affine encoder")
class LeftInverse:
    """A full-column-rank probe bank permits exact reconstruction of its source."""

    def __init__(self, normals, bias):
        if torch.linalg.matrix_rank(normals) != normals.shape[1]:
            raise ValueError("the encoder must have full column rank")
        self.normals, self.bias = normals, bias
        self.inverse = torch.linalg.pinv(normals.T)

    def encode(self, z):
        return z @ self.normals.T + self.bias

    def decode(self, w):
        return (w - self.bias) @ self.inverse

    def probe(self, z, i):
        return self.encode(z)[..., i]


@construction("components", "COMP", "Direct sum of components")
def sum_components(w):
    """Sum ambient component vectors, including the residual block."""
    return w.sum(-1)


@construction("subspace", "SUB", "Projection onto a direct summand")
class Subspaces:
    """Oblique components in the supplied column bases plus the orthogonal residual."""

    def __init__(self, bases):
        bases = tuple(bases)
        joined = torch.cat(bases, dim=1)
        if torch.linalg.matrix_rank(joined) != joined.shape[1]:
            raise ValueError("the component bases must form a direct sum")
        inverse = torch.linalg.pinv(joined)
        slices = inverse.split([b.shape[1] for b in bases])
        self.projectors = [basis @ rows for basis, rows in zip(bases, slices)]
        self.projectors.append(
            torch.eye(len(joined), device=joined.device, dtype=joined.dtype)
            - sum(self.projectors)
        )

    def probe(self, z, i):
        return z @ self.projectors[i].T

    @realization(sum_components)
    def encode(self, z):
        return torch.stack([self.probe(z, i) for i in range(len(self.projectors))], -1)


@construction("sparseae", "SAE", "Rectified sparse autoencoder")
@dataclass
class SparseDictionary:
    """Rectify affine analysis coefficients and synthesize with a fitted affine decoder."""

    analysis: Tensor
    bias: Tensor
    atoms: Tensor
    offset: Tensor

    def encode(self, z):
        return (z @ self.analysis.T + self.bias).relu()

    def decode(self, w):
        return w @ self.atoms + self.offset

    def probe(self, z, i):
        return self.encode(z)[..., i]


def largest_indices(scores, count):
    """Break ties by the original feature index, as in the catalogue."""
    if not 1 <= count <= scores.shape[-1]:
        raise ValueError("invalid number of retained features or groups")
    return scores.argsort(dim=-1, descending=True, stable=True)[..., :count]


@construction("topk-ae", "TOP", "Top-k sparse autoencoder")
@dataclass
class TopKDictionary(SparseDictionary):
    """Keep the largest positive coefficients at each position."""

    keep: int

    def encode(self, z):
        a = super().encode(z)
        ix = largest_indices(a, self.keep)
        return torch.zeros_like(a).scatter(-1, ix, a.gather(-1, ix))


@construction("group-ae", "GROUP", "Group sparse autoencoder")
@dataclass
class GroupDictionary:
    """Keep the highest-norm concept blocks and linearly decode the retained vectors."""

    analysis: Tensor  # k × m × d
    atoms: Tensor  # k × m × d
    keep: int
    bias: Tensor
    offset: Tensor

    @classmethod
    def from_groups(cls, analysis, atoms, biases, offset, keep):
        """Embed differently sized blocks into a shared axis using zero padding."""
        analysis, atoms, biases = tuple(analysis), tuple(atoms), tuple(biases)
        if not analysis or len(analysis) != len(atoms) or len(analysis) != len(biases):
            raise ValueError("supply analysis, synthesis and bias for every group")
        width = max(len(a) for a in analysis)

        def pad(x):
            return torch.cat((x, x.new_zeros((width - len(x), *x.shape[1:]))))

        for a, u, b in zip(analysis, atoms, biases):
            if a.ndim != 2 or u.shape != a.shape or b.shape != (len(a),):
                raise ValueError(
                    "group analysis and synthesis rows must match its bias"
                )
        return cls(
            torch.stack([pad(a) for a in analysis]),
            torch.stack([pad(u) for u in atoms]),
            keep,
            torch.stack([pad(b) for b in biases], -1),
            offset,
        )

    def encode(self, z):
        w = torch.einsum("...d,kmd->...mk", z, self.analysis) + self.bias
        norm = w.norm(dim=-2)
        ix = largest_indices(norm, self.keep)
        return w * torch.zeros_like(norm).scatter_(-1, ix, 1).unsqueeze(-2)

    def decode(self, w):
        return torch.einsum("...mk,kmd->...d", w, self.atoms) + self.offset

    def probe(self, z, i):
        return self.encode(z)[..., i]


@construction("similarity-ae", "SIM", "Thresholded normalized similarities")
@dataclass
class SimilarityDictionary:
    """Threshold cosine similarities, L2-normalize retained scores and apply a fitted decoder."""

    directions: Tensor
    threshold: float
    decode_network: Callable

    def encode(self, z):
        directions = normalize(self.directions, dim=-1)
        cosine = normalize(z, dim=-1) @ directions.T
        scores = torch.where(cosine >= self.threshold, cosine, 0)
        return normalize(scores, p=2, dim=-1)

    def decode(self, w):
        return self.decode_network(w)

    def probe(self, z, i):
        return self.encode(z)[..., i]


@construction("pca", "PCA", "Principal component autoencoder")
class PCA(LinearDictionary):
    """Center features and project onto the leading right singular vectors."""

    @classmethod
    def fit(cls, states, k):
        if not 1 <= k <= min(states.shape) or states.ndim != 2:
            raise ValueError("expected a sample of vectors and a valid rank")
        mean = states.mean(0)
        return cls(torch.linalg.svd(states - mean, full_matrices=False).Vh[:k], mean)


@construction("kl-fit", "KLF", "Distribution-regularized dictionary loss")
def predictive_dictionary_loss(features, coefficients, atoms, probability, penalty):
    """Half the squared reconstruction loss plus forward KL at each observation."""
    if penalty <= 0 or any((t < 0).any() for t in (features, coefficients, atoms)):
        raise ValueError(
            "expected nonnegative factors and features and a positive KL penalty"
        )
    decoded = coefficients @ atoms
    p, q = probability(features), probability(decoded)
    divergence = torch.special.xlogy(p, p) - torch.special.xlogy(p, q)
    return 0.5 * (features - decoded).square().sum() + penalty * divergence.sum()
