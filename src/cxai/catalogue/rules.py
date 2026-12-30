"""Numerical readouts, coalition games and spatial allocations."""

from itertools import combinations
from math import comb

import torch
from torch.nn.functional import cosine_similarity

from .definitions import construction
from .spatial import magnitude
from .vector import IntegratedGradients, score_gradient


@construction(
    "saturating-presence",
    "SAT",
    "Rational saturation",
    domain=r"$[0,\infty)$",
    expression=r"$v_i/(a+v_i)$, $a>0$",
)
def rational_presence(v, i=None, *, scale=1.0):
    """Bound a nonnegative coordinate at a fixed positive scale."""
    if scale <= 0 or (v < 0).any():
        raise ValueError("expected nonnegative responses and a positive scale")
    return v / (scale + v)


@construction(
    "exponential-presence",
    "EXPSAT",
    "Exponential saturation",
    expression=r"$1-\exp(-v_i/a)$ for $v_i\ge 0$, $a>0$",
)
def saturate(v, i=None, *, scale=1.0):
    """Map a nonnegative response to one minus its exponential survival."""
    if scale <= 0 or (v < 0).any():
        raise ValueError("expected nonnegative responses and a positive scale")
    return -torch.expm1(-v / scale)


@construction(
    "cosine",
    "COS",
    "Cosine probe",
    expression=r"$\langle z,u\rangle/(\|z\|_2\|u\|_2)$ for nonzero vectors",
)
def cosine(z, direction):
    """Measure cosine similarity on nonzero features and directions."""
    if (z.norm(dim=-1) == 0).any() or (direction.norm(dim=-1) == 0).any():
        raise ValueError("cosine requires nonzero vectors")
    return cosine_similarity(z, direction, dim=-1)


@construction(
    "coverage",
    "MEAN",
    "Mean presence",
    domain=r"$[0,1]^G$",
    expression=r"$\frac{1}{|G|}\sum_{s\in G}v_i(s)$",
)
def coverage(v, i=None):
    """Average a coefficient field on its native scale or a bounded mask for coverage."""
    return v.mean()


@construction(
    "identity-relevance",
    "ID",
    "Identity relevance",
    expression=r"$\tau_i(a)=a_i$ on $[0,1]^k$",
)
def identity_relevance(a):
    """Retain bounded attribution values as relevances."""
    return a


@construction(
    "positive-contribution",
    "POS",
    "Positive contribution",
    attribution=r"$\mathbb R$",
    expression=r"$\mathbf1\{a_i>0\}$",
)
def positive(a):
    """Mark strictly positive signed contributions."""
    return (a > 0).to(a)


@construction(
    "relative-magnitude",
    "REL",
    "Relative magnitude",
    expression=r"$|a_i|/\sum_j|a_j|$ for nonzero mass, otherwise zero",
)
def relative(a):
    """Normalize absolute contributions across concepts; return zero at zero mass."""
    mass = a.abs().sum()
    return a.abs() / torch.where(mass > 0, mass, 1)


@construction(
    "sensitivity-magnitude",
    "MAG",
    "Magnitude of directional sensitivity",
    expression=r"$1-\exp(-|\langle\nabla g(z),\nabla p_i(z)\rangle|/a)$, $a>0$",
)
def sensitivity(score, probe, z, scale=1.0):
    """Bound the inner product of latent score and probe gradients."""
    if scale <= 0:
        raise ValueError("expected a positive scale")
    return magnitude(
        (score_gradient(score, z) * score_gradient(probe, z)).sum() / scale
    )


@construction(
    "gradinput",
    "GI",
    "Gradient times input",
    representation=r"$\subseteq\prod_j\mathcal V_j$\newline $\mathcal V_j\subseteq\mathbb R^{m_j}$",
    range=r"$\mathbb R$",
    expression=r"$\langle\nabla_i\gamma(v),v_i\rangle$",
)
def grad_input(score, w):
    """Coordinate contributions at the observed representation for a scalar score."""
    return w * score_gradient(score, w)


@construction(
    "detector-ig",
    "IG",
    "Detector integrated gradients",
    range=r"$\mathbb R$",
    expression=r"$\operatorname{IG}_\omega(F_i;x,x^0)$",
)
def detector_ig(detector, x, reference, steps=32):
    """Input contributions for the detector difference relative to a supplied reference."""
    return IntegratedGradients(detector, steps, reference)(x)


@construction(
    "insertion",
    "INS",
    "Single-block insertion",
    representation=r"$\subseteq\prod_j\mathcal V_j$",
    range=r"$\mathbb R$",
    expression=r"$\gamma(v^{\{i\}})-\gamma(v^0)$",
)
def insertion(score, w, reference):
    """Change in score when each concept alone takes its observed value."""
    game = coalition(score, w, reference)
    return torch.stack([game({i}) - game(set()) for i in range(w.shape[-1])])


@construction(
    "coalition",
    "GAME",
    "Baseline coalition game",
    expression=r"$J\mapsto\gamma(v^J)$ with unselected blocks set to the reference",
)
def coalition(score, w, reference):
    """Return a value function retaining observed values only for selected blocks."""

    def value(indices):
        v = reference.clone()
        ids = sorted(indices)
        v[..., ids] = w[..., ids]
        return score(v)

    return value


@construction(
    "shapley-allocation",
    "SH",
    "Exact coalition allocation",
    expression=r"$\mathbb E[F(J\cup\{i\})-F(J)]$ for predecessors $J$ in a uniform random permutation",
)
def shapley_allocation(value, n):
    """Average marginal contributions over predecessor sets with permutation weights."""
    if n < 1:
        raise ValueError("expected at least one player")
    values = {}

    def cached(s):
        key = frozenset(s)
        if key not in values:
            values[key] = value(key)
        return values[key]

    result = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        term = 0
        for size in range(n):
            for subset in combinations(others, size):
                term += (cached((*subset, i)) - cached(subset)) / (
                    n * comb(n - 1, size)
                )
        result.append(term)
    return torch.stack(result)


@construction(
    "shapley",
    "SH",
    "Baseline Shapley",
    representation=r"$\subseteq\prod_j\mathcal V_j$",
    range=r"$\mathbb R$",
    expression=r"$\mathbb E_J[\gamma(v^{J\cup\{i\}})-\gamma(v^J)]$",
)
def shapley(score, w, reference):
    """Exact Shapley allocation to concept blocks along the last axis."""
    return shapley_allocation(coalition(score, w, reference), w.shape[-1])


@construction(
    "grouped",
    "GRP",
    "Grouped Shapley",
    expression=r"$\mathbb E[\gamma(v^{J\cup\{i\}})-\gamma(v^J)]$ with predecessors sampled by permuting groups and then their members",
)
def grouped_shapley(score, w, reference):
    """Owen allocation for a tensor of parts × blocks, averaging both levels of order."""
    parts, blocks = w.shape
    columns = []
    for i in range(blocks):
        total = w.new_zeros(parts)
        others = [j for j in range(blocks) if j != i]
        for size in range(blocks):
            for before in combinations(others, size):
                state = reference.clone()
                state[:, list(before)] = w[:, list(before)]

                def value(selected):
                    v = state.clone()
                    ids = sorted(selected)
                    v[ids, i] = w[ids, i]
                    return score(v)

                total += shapley_allocation(value, parts) / (
                    blocks * comb(blocks - 1, size)
                )
        columns.append(total)
    return torch.stack(columns, -1)


@construction(
    "region",
    "REG",
    "Region Shapley",
    expression=r"$\phi_S/|S|$ per pixel in region $S$ with Shapley value $\phi_S$",
)
def region_shapley(score, x, reference, regions):
    """Split each exact region value equally over pixels belonging to that region."""
    labels, inverse, counts = regions.unique(return_inverse=True, return_counts=True)

    def value(selected):
        mask = torch.zeros_like(regions, dtype=torch.bool)
        for i in selected:
            mask |= regions == labels[i]
        while mask.ndim < x.ndim:
            mask = mask.unsqueeze(-1)
        return score(torch.where(mask, x, reference))

    return (shapley_allocation(value, len(labels)) / counts)[inverse]


@construction(
    "smoothgrad",
    "SG",
    "Concept SmoothGrad",
    expression=r"$n^{-1}\sum_j\nabla\gamma(v+\epsilon_j)$",
)
def smoothgrad(score, w, noise):
    """Average gradients at the supplied draws of centered Gaussian noise."""
    return torch.stack([score_gradient(score, w + epsilon) for epsilon in noise]).mean(
        0
    )


@construction(
    "sobol",
    "SOB",
    "Total Sobol indices",
    range=r"$\mathbb R$",
    assumptions=r"Scalar score",
    expression=r"$\displaystyle\frac{\mathbb E[\operatorname{Var}(Q_v\mid M_{-i})]}{\operatorname{Var}(Q_v)}$",
)
def sobol(score, w, a, b):
    """Jansen estimate with two independent samples of concept masks, one per row."""
    if a.shape != b.shape or a.ndim != 2 or a.shape[-1] != len(w) or len(a) < 2:
        raise ValueError("expected two aligned mask samples with at least two rows")

    def evaluate(masks):
        return torch.stack([score(w * m) for m in masks])

    ya = evaluate(a)
    variance = torch.cat((ya, evaluate(b))).var(unbiased=False)
    if variance == 0:
        return torch.zeros_like(w)
    result = []
    for i in range(len(w)):
        swapped = a.clone()
        swapped[:, i] = b[:, i]
        result.append((ya - evaluate(swapped)).square().mean() / (2 * variance))
    return torch.stack(result)


@construction(
    "recovery-min",
    "MIN",
    "DCR score recovery",
    attribution=r"$[0,1]$",
    range=r"$[0,1]$",
    expression=r"$\min_i a_i$",
)
class Minimum:
    """Take the minimum gated truth degree."""

    def __call__(self, terms):
        return terms.min()


@construction(
    "minimum-indicator",
    "MIN",
    "All minimizing literals",
    attribution=r"$[0,1]$",
    expression=r"$\mathbf1\{a_i=\min_j a_j\}$",
)
def minimum_indicator(terms):
    """Mark every minimizing literal, including all ties."""
    return (terms == terms.min()).to(terms)


@construction(
    "nonzero-contribution",
    "NZ",
    "Nonzero contribution",
    attribution=r"$\mathbb R$",
    expression=r"$\mathbf1\{a_i\ne0\}$",
)
def nonzero_contribution(terms):
    """Mark concepts with a nonzero signed contribution."""
    return (terms != 0).to(terms)


@construction(
    "focal-score",
    "FOC",
    "Maximum minus mean similarity",
    expression=r"$\max_s v_i(s)-|G|^{-1}\sum_s v_i(s)$",
)
def focal_score(v, i):
    """Read the strongest response minus the spatial mean."""
    return v.max() - v.mean()


@construction(
    "logit-mean",
    "LM",
    "Mean-logit readout",
    expression=r"$\operatorname{sigmoid}(a\,\operatorname{mean}_s\operatorname{logit}(m(s))+b)$ for cell values in $(0,1)$, otherwise zero",
)
def logit_mean(field, grid, *, scale=1.0, offset=0.0):
    """Average cell logits and undo any affine calibration used to display them."""
    if ((field <= 0) | (field >= 1)).any():
        return field.new_zeros(())
    if grid is not None:
        gh, gw = grid
        height, width = field.shape
        if gh > height or gw > width:
            raise ValueError("input grid must cover the latent grid")
        iy = (torch.arange(gh, device=field.device) * height + gh - 1) // gh
        ix = (torch.arange(gw, device=field.device) * width + gw - 1) // gw
        field = field[iy[:, None], ix]
    # With equal-area replication, the pixel and cell means coincide.
    return (scale * field.logit().mean() + offset).sigmoid()


@construction(
    "allocmax",
    "MAX",
    "Maximum allocation",
    expression=r"$a_i\,\mathbf 1\{s\in M_i\}/|M_i|$ for $M_i=\arg\max_t v_i(t)$",
)
def max_allocation(fields, terms):
    """Split a pooled term equally over its maximizing positions."""
    ties = fields == fields.amax((0, 1))
    return terms * ties / ties.sum((0, 1))


@construction(
    "union",
    "UNION",
    "Union of segment supports",
    expression=r"$\mathbf1\{\omega\in\bigcup\mathcal S_i(x)\}$",
)
def union(masks):
    """Take the union along the first (segment) axis."""
    return masks.bool().any(dim=0)


@construction(
    "rescale-native",
    "ATAN",
    "Bounded native activation",
    expression=r"$\tfrac12+\arctan(t)/\pi$ for native score $t$",
)
def rescale_native(score, v, i):
    """Apply 1/2 + arctan(t)/π to the native scalar score t of one block.
    The rescaling is strictly increasing in exact arithmetic.
    """
    return 0.5 + torch.atan(score(v, i).double()) / torch.pi
