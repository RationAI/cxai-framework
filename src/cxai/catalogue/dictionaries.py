"""Fixed fitted encoders and decoders. Features occupy the final axis."""

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .channels import AffineHead
from .definitions import construction, realization
from .model import ReferenceSum
from .tokens import class_terms


@construction(
    "change-coordinates",
    "LIN",
    "Dictionary change of coordinates",
    latent=r"$\mathbb R^d$",
    representation=r"$\mathbb R^k$",
    encoder=r"$(L(z-\mu))_i$",
    decoder=r"$\mu+L^\dagger v$",
)
class LinearDictionary:
    """Minimum-norm coefficients of a synthesis dictionary with row atoms."""

    def __init__(self, atoms: Tensor, offset=0):
        self.atoms, self.offset = atoms, offset
        self.analysis = torch.linalg.pinv(atoms)
        self.k = len(atoms)

    def encode(self, z):
        return (z - self.offset) @ self.analysis

    def decode(self, w):
        return w @ self.atoms + self.offset

    def probe(self, z, i):
        return self.encode(z)[..., i]


@construction(
    "left-inverse-ae",
    "LEFT",
    "Left inverse of an affine encoder",
    latent=r"$\mathbb R^d$",
    representation=r"$\mathbb R^k$",
    encoder=r"$(Az+b_0)_i$",
    decoder=r"$A^\dagger(v-b_0)$",
)
class LeftInverse:
    """A full-column-rank probe bank permits exact reconstruction of its source."""

    def __init__(self, normals, bias):
        if torch.linalg.matrix_rank(normals) != normals.shape[1]:
            raise ValueError("the encoder must have full column rank")
        self.normals, self.bias = normals, bias
        self.k = len(normals)
        self.inverse = torch.linalg.pinv(normals.T)

    def encode(self, z):
        return z @ self.normals.T + self.bias

    def decode(self, w):
        return (w - self.bias) @ self.inverse

    def probe(self, z, i):
        return self.encode(z)[..., i]


@realization(class_terms)
@dataclass(frozen=True)
class InverseTerms:
    """Pull the selected affine row back through the left inverse."""

    encoder: LeftInverse
    head: AffineHead

    def __call__(self, w):
        return class_terms(w, weights=self.encoder.inverse @ self.head.weight)


@dataclass(frozen=True)
class InverseSum(ReferenceSum):
    """Correct the intercept for the encoder's translation when binding the method."""

    encoder: LeftInverse
    head: AffineHead
    reference: float = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if isinstance(self.encoder, LeftInverse) and isinstance(self.head, AffineHead):
            offset = self.head.bias - self.encoder.bias @ (
                self.encoder.inverse @ self.head.weight
            )
            super().__init__(offset)


@construction(
    "components",
    "COMP",
    "Direct sum of components",
    latent=r"$\mathbb R^d$",
    representation=r"$\prod_i H_i$",
    encoder=r"$P_i z$",
    decoder=r"$\sum_i v_i$",
)
def sum_components(w):
    """Sum ambient component vectors, including the residual block."""
    return w.sum(-1)


@construction(
    "subspace",
    "SUB",
    "Projection onto a direct summand",
    domain=r"$\mathbb R^d$",
    codomain=r"$H$",
    expression=r"$Pz$",
)
class Subspaces:
    """Oblique components in the supplied column bases plus the orthogonal residual."""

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

    @realization(sum_components)
    def encode(self, z):
        parts = [self.probe(z, i) for i in range(self.k - 1)]
        return torch.stack([*parts, z - sum(parts)], -1)

    decode = staticmethod(sum_components)


@construction(
    "sparseae",
    "SAE",
    "Rectified sparse autoencoder",
    latent=r"$\mathbb R^d$",
    representation=r"$[0,\infty)^k$",
    encoder=r"$\max(0,a_i(z))$",
    decoder=r"$\mathbf b+\sum_i v_i \mathbf u_i$",
)
@dataclass
class SparseDictionary:
    """Rectify affine analysis coefficients and synthesize with a fitted affine decoder."""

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

    def probe(self, z, i):
        return self.encode(z)[..., i]


def largest_indices(scores, count):
    """Break ties by the original feature index, as in the catalogue."""
    if not 1 <= count <= scores.shape[-1]:
        raise ValueError("invalid number of retained features or groups")
    return scores.argsort(dim=-1, descending=True, stable=True)[..., :count]


@construction(
    "topk-ae",
    "TOP",
    "Top-k sparse autoencoder",
    latent=r"$\mathbb R^d$",
    representation=r"$[0,\infty)^k$",
    encoder=r"$\mathbf1\{i\in J_K(z)\}\max\{0,a_i(z)\}$",
    decoder=r"$\mathbf b+\sum_i v_i \mathbf u_i$",
)
@dataclass
class TopKDictionary(SparseDictionary):
    """Keep the largest positive coefficients at each position."""

    keep: int

    def encode(self, z):
        a = super().encode(z)
        ix = largest_indices(a, self.keep)
        return torch.zeros_like(a).scatter(-1, ix, a.gather(-1, ix))


@construction(
    "group-ae",
    "GROUP",
    "Group sparse autoencoder",
    latent=r"$\mathbb R^d$",
    representation=r"$\prod_i\mathbb R^{m_i}$",
    encoder=r"$\mathbf1\{i\in J(z)\}a_i(z)$",
    decoder=r"$\mathbf b+\sum_i \mathbf U_i v_i$",
)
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

    def probe(self, z, i):
        return self.encode(z)[..., i]


@construction(
    "similarity-ae",
    "SIM",
    "Thresholded normalized similarities",
    latent=r"$(\mathbb R^d)^G$",
    representation=r"$([0,1]^G)^k$",
    encoder=r"$s\mapsto p_i(z(s))$",
    decoder=r"$D_\star(v)$",
)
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


@construction(
    "pca",
    "PCA",
    "Principal component autoencoder",
    latent=r"$\mathbb R^d$",
    representation=r"$\mathbb R^k$",
    encoder=r"$\langle \mathbf u_i,z-\mu\rangle$",
    decoder=r"$\mu+\sum_i v_i \mathbf u_i$",
)
class PCA(LinearDictionary):
    """Center features and project onto the leading right singular vectors."""

    @classmethod
    def fit(cls, states, k):
        if states.ndim != 2 or not 1 <= k <= min(states.shape):
            raise ValueError("expected a sample of vectors and a valid rank")
        mean = states.mean(0)
        return cls(torch.linalg.svd(states - mean, full_matrices=False).Vh[:k], mean)


@construction(
    "kl-fit",
    "KLF",
    "Distribution-regularized dictionary loss",
    expression=r"$\tfrac12\sum_j\|z_j-D(v_j)\|_2^2+\lambda\sum_j\operatorname{KL}(p(z_j)\,\|\,p(D(v_j)))$, $\lambda>0$",
)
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
