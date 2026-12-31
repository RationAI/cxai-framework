"""Fixed fitted encoders and decoders. Features occupy the final axis."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .channels import identity
from .contracts import AffineDecoder, ExactAutoencoder, LinearDecoder
from .definitions import kind, owner


class LinearDictionary(AffineDecoder):
    """Represent each state by minimum-norm coefficients over the rows of atoms.

    Encoding first subtracts the offset. Decoding adds it back. States
    outside the shifted row span are projected onto it.
    """

    def __init__(self, atoms: Tensor, offset=0):
        self.atoms, self.offset = atoms, offset
        self.analysis = torch.linalg.pinv(atoms)
        self.k = len(atoms)

    def encode(self, z):
        return (z - self.offset) @ self.analysis

    def decode(self, w):
        return w @ self.atoms + self.offset

    def pullback(self, weight):
        return self.atoms @ weight

    def probe(self, z, i):
        return self.encode(z)[..., i]


class LeftInverse(ExactAutoencoder, AffineDecoder):
    """Encode a state by one affine response per row of normals.

    The rows must span the input space. Subtracting the bias and applying
    the pseudoinverse then recovers every encoded state. Arbitrary response
    vectors need not be attainable when there are more rows than dimensions.
    """

    def __init__(self, normals, bias):
        if torch.linalg.matrix_rank(normals) != normals.shape[1]:
            raise ValueError("the encoder must have full column rank")
        self.normals, self.bias = normals, bias
        self.k = len(normals)
        self.inverse = torch.linalg.pinv(normals.T)

    @property
    def offset(self):
        return -self.bias @ self.inverse

    def pullback(self, weight):
        return self.inverse @ weight

    def score_offset(self, weight):
        return -self.bias @ self.pullback(weight)

    def encode(self, z):
        return z @ self.normals.T + self.bias

    def decode(self, w):
        return (w - self.bias) @ self.inverse

    def probe(self, z, i):
        return self.encode(z)[..., i]


def sum_components(w):
    """Sum ambient component vectors, including the residual block."""
    return w.sum(-1)


def decoder_kind(decoder):
    """Distinguish a linear map from one with a possible translation."""
    if decoder is identity or decoder is sum_components:
        return LinearDecoder
    return decoder if isinstance(decoder, type) else kind(owner(decoder, "decode"))


def is_affine_decoder(decoder):
    return issubclass(decoder_kind(decoder), AffineDecoder)


def is_linear_decoder(decoder):
    return issubclass(decoder_kind(decoder), LinearDecoder)


class Subspaces(ExactAutoencoder, LinearDecoder):
    """Oblique components in the supplied column bases plus the orthogonal residual."""

    def state_dict(self):
        return dict(bases=[basis for basis, _ in self.factors])

    def __init__(self, bases):
        bases = tuple(bases)
        if not bases or any(
            b.ndim != 2 or not b.numel() or b.shape[0] != bases[0].shape[0]
            for b in bases
        ):
            raise ValueError("expected nonempty bases in one ambient space")
        joined = torch.cat(bases, dim=1)
        if torch.linalg.matrix_rank(joined) != joined.shape[1]:
            raise ValueError("the component bases must form a direct sum")
        # For a coordinate-aligned span, solve on the active axes directly.
        # This avoids spurious tiny residuals from the SVD on exact toy bases.
        active = joined.any(dim=1)
        if active.sum() == joined.shape[1]:
            inverse = torch.zeros_like(joined.T)
            inverse[:, active] = torch.linalg.inv(joined[active])
        else:
            inverse = torch.linalg.pinv(joined)
        slices = inverse.split([b.shape[1] for b in bases])
        # Store only low-rank factors, even for thousands of channels.
        self.factors = tuple(zip(bases, slices))
        self.k = len(bases) + 1

    @property
    def projectors(self):
        """Materialize dense projectors only when explicitly requested."""
        parts = [basis @ rows for basis, rows in self.factors]
        eye = torch.eye(len(parts[0]), device=parts[0].device, dtype=parts[0].dtype)
        return [*parts, eye - sum(parts)]

    def probe(self, z, i):
        if i == self.k - 1:
            return z - sum(self.probe(z, j) for j in range(i))
        basis, rows = self.factors[i]
        return (z @ rows.T) @ basis.T

    def encode(self, z):
        parts = [self.probe(z, i) for i in range(self.k - 1)]
        return torch.stack([*parts, z - sum(parts)], -1)

    decode = staticmethod(sum_components)


@dataclass
class SparseDictionary(AffineDecoder):
    """Rectify affine analysis coefficients and synthesize with a fitted affine decoder."""

    def state_dict(self):
        return dict(
            analysis=self.analysis, bias=self.bias, atoms=self.atoms, offset=self.offset
        )

    analysis: Tensor
    bias: Tensor
    atoms: Tensor
    offset: Tensor

    @property
    def k(self):
        return len(self.analysis)

    def encode(self, z):
        return (z @ self.analysis.T + self.bias).relu()

    def decode(self, w):
        return w @ self.atoms + self.offset

    def pullback(self, weight):
        return self.atoms @ weight

    def probe(self, z, i):
        return self.encode(z)[..., i]


def largest_indices(scores, count):
    """Break ties by the original feature index."""
    if not 1 <= count <= scores.shape[-1]:
        raise ValueError("invalid number of retained features or groups")
    return scores.argsort(dim=-1, descending=True, stable=True)[..., :count]


@dataclass
class TopKDictionary(SparseDictionary):
    """Keep the largest positive coefficients at each position."""

    keep: int

    def encode(self, z):
        a = super().encode(z)
        ix = largest_indices(a, self.keep)
        return torch.zeros_like(a).scatter(-1, ix, a.gather(-1, ix))


@dataclass
class GroupDictionary(AffineDecoder):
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

    @property
    def k(self):
        return len(self.analysis)

    def encode(self, z):
        w = torch.einsum("...d,kmd->...mk", z, self.analysis) + self.bias
        norm = w.norm(dim=-2)
        ix = largest_indices(norm, self.keep)
        return w * torch.zeros_like(norm).scatter_(-1, ix, 1).unsqueeze(-2)

    def decode(self, w):
        return torch.einsum("...mk,kmd->...d", w, self.atoms) + self.offset

    def pullback(self, weight):
        return (self.atoms @ weight).T

    def probe(self, z, i):
        return self.encode(z)[..., i]


@dataclass
class SimilarityDictionary:
    """Threshold cosine similarities, L2-normalize retained scores and apply a fitted decoder."""

    directions: Tensor
    threshold: float
    decode_network: Callable

    @property
    def k(self):
        return len(self.directions)

    def encode(self, z):
        directions = normalize(self.directions, dim=-1)
        cosine = normalize(z, dim=-1) @ directions.T
        scores = torch.where(cosine >= self.threshold, cosine, 0)
        return normalize(scores, p=2, dim=-1)

    def decode(self, w):
        return self.decode_network(w)

    def probe(self, z, i):
        return self.encode(z)[..., i]


class PCA(LinearDictionary):
    """Center features and project onto the leading right singular vectors."""

    def state_dict(self):
        return dict(atoms=self.atoms, offset=self.offset)

    @classmethod
    def fit(cls, states, k):
        if states.ndim != 2 or not 1 <= k <= min(states.shape):
            raise ValueError("expected a sample of vectors and a valid rank")
        mean = states.mean(0)
        return cls(torch.linalg.svd(states - mean, full_matrices=False).Vh[:k], mean)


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
