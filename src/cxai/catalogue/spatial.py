"""Spatial constructions. Tensor fields use the first two axes for space."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from scipy.optimize import nnls
from torch import Tensor
from torch.nn.functional import interpolate

from cxai.catalogue.definitions import Attribute, OnInputs, Parameter, construction
from cxai.explanation import UndefinedLocalization


def stack_concepts(values: Iterable, *, like: Tensor | None = None) -> Tensor:
    """Collect scalar or spatial concept blocks along the last tensor axis."""
    values = tuple(values)
    if like is None:
        like = next((v for v in values if isinstance(v, Tensor)), None)
    if like is None:
        return torch.as_tensor(values, dtype=torch.float64)
    return torch.stack(
        [torch.as_tensor(v, dtype=like.dtype, device=like.device) for v in values],
        dim=-1,
    )


def field_localizator(representations: Callable, display: Callable) -> OnInputs:
    """Display concept i's field on the input image grid."""
    return OnInputs(display, lambda x, i: (representations(x)[..., i], x.shape[:2]))


@construction(
    "nmf",
    "NMF",
    "Nonnegative matrix factorization",
    latent=r"$[0,\infty)^d$",
    representation=r"$[0,\infty)^k$",
    encoder=r"$n_i(z)=t_i^\star$ for $t^\star$ in\newline $\displaystyle\arg\min_{t\in\mathcal V}\!\left\|z-\textstyle\sum_j t_j \mathbf u_j\right\|_2^2$",
    decoder=r"$\sum_i v_i \mathbf u_i$",
)
@dataclass(frozen=True)
class NMF:
    """With dictionary rows fixed, encode each cell by nonnegative least squares.
    Decode by summing the rows weighted by their coefficients. The CPU NNLS
    solver requires independent rows so each cell has a unique encoding.
    """

    U: Tensor
    exact_rays: bool = False

    @property
    def k(self):
        return len(self.U)

    def __post_init__(self):
        if self.U.dtype not in (torch.float32, torch.float64):
            raise ValueError("use a float32 or float64 dictionary")
        if (
            self.U.ndim != 2
            or not self.U.numel()
            or not self.U.isfinite().all()
            or (self.U < 0).any()
        ):
            raise ValueError("expected a finite nonempty nonnegative dictionary matrix")
        if torch.linalg.matrix_rank(self.U) != len(self.U):
            raise ValueError(
                "this solver requires linearly independent dictionary rows"
            )

    def encode(self, z: Tensor) -> Tensor:
        if z.ndim < 1 or not z.numel() or z.shape[-1] != self.U.shape[1]:
            raise ValueError(
                "expected a nonempty feature tensor with a final channel axis"
            )
        if (
            z.device != self.U.device
            or z.dtype != self.U.dtype
            or not z.isfinite().all()
            or (z < 0).any()
        ):
            raise ValueError(
                "expected finite nonnegative features matching the dictionary dtype and device"
            )
        matrix = self.U.detach().cpu().double().T.contiguous().numpy()
        cells = z.detach().cpu().double().reshape(-1, z.shape[-1]).numpy()
        # A cell exactly on a dictionary ray has a unique one-sparse solution.
        # NNLS roundoff in other coefficients can otherwise become a whole
        # spurious map after min-max scaling. Only accept exact equality.
        peaks = matrix.argmax(axis=0)
        coefficients = []
        for cell in cells:
            solution = nnls(matrix, cell)[0]
            if self.exact_rays and (solution > 0).sum() > 1:
                j = solution.argmax()
                scale = cell[peaks[j]] / matrix[peaks[j], j]
                if (cell == scale * matrix[:, j]).all():
                    solution.fill(0)
                    solution[j] = scale
            coefficients.append(torch.from_numpy(solution))
        return torch.stack(coefficients).to(z).reshape(*z.shape[:-1], len(self.U))

    def probe(self, z: Tensor, i: int) -> Tensor:
        """The coefficient of dictionary row i at each spatial location."""
        return self.encode(z)[..., i]

    def decode(self, w: Tensor) -> Tensor:
        return w @ self.U


@construction(
    "pooled-head",
    "GAP",
    "Pooled affine head",
    expression=r"$g(z)=a\bigl(|G|^{-1}\sum_{s\in G}z(s)\bigr)$ for $\mathcal Z=T^G$",
)
@dataclass(frozen=True)
class GAP:
    """Mean over cells followed by the selected affine class functional."""

    weight: Tensor
    bias: float

    def __post_init__(self):
        if self.weight.ndim != 1 or not self.weight.numel():
            raise ValueError("expected one weight vector for the selected class")

    def __call__(self, z: Tensor) -> Tensor:
        if z.ndim != 3 or not z.numel() or z.shape[-1] != len(self.weight):
            raise ValueError(
                "expected a nonempty H × W × channels feature field matching the head"
            )
        return z.mean(dim=(0, 1)) @ self.weight + self.bias


@construction(
    "allocmean",
    "MEAN",
    "Mean coefficient contribution",
    expression=r"$|G|^{-1}\sum_{s\in G}v_i(s)\,w^\top \mathbf u_i$",
)
@dataclass(frozen=True)
class MeanContribution:
    """Multiply each concept’s mean coefficient by its class weight. Adding the
    intercept to the resulting contributions recovers the decoded logit.
    """

    dictionary: Tensor
    head: GAP

    def __post_init__(self):
        # Check dimensions when the method binds both parameters.
        if isinstance(self.dictionary, Attribute) or isinstance(self.head, Parameter):
            return
        if self.dictionary.shape[1] != len(self.head.weight):
            raise ValueError(
                "dictionary and head must use the same number of feature channels"
            )

    def per_cell(self, w: Tensor) -> Tensor:
        """Signed cell terms whose spatial sum gives the pooled contributions."""
        height, width = w.shape[:2]
        return w * self.class_weights / (height * width)

    def recover(self, contributions: Tensor) -> Tensor:
        return contributions.sum() + self.head.bias

    @property
    def class_weights(self) -> Tensor:
        return self.dictionary @ self.head.weight

    def __call__(self, w: Tensor) -> Tensor:
        return w.mean(dim=(0, 1)) * self.class_weights


@construction(
    "concept-mask",
    "MASK",
    "Coefficient mask",
    expression=r"$\mathbf1\{\psi_{i,x}(d_i(x)(\omega))>\theta_i\}$",
)
def mask(field: Tensor, size: tuple[int, int]) -> Tensor:
    """Bilinearly resize one field to the image grid and mark values strictly above
    the midpoint of its range. A constant field gives an empty mask.
    """
    # Bilinear interpolation preserves constants mathematically. Centering first
    # avoids magnifying interpolation roundoff into a spurious nonzero mask.
    centered = field - field.amin()
    resized = interpolate(
        centered[None, None], size=size, mode="bilinear", align_corners=False
    )[0, 0]
    low, high = resized.aminmax()
    # Equivalent to strict threshold 0.5 after min–max scaling; constants give zero.
    return (resized - low > (high - low) / 2).to(field.dtype)


@construction(
    "transfer",
    "TR",
    "Transfer of cell contributions",
    range=r"$\mathbb R$",
    expression=r"$\displaystyle\frac{a_i(U_x(\omega))}{|U_x^{-1}(\{U_x(\omega)\})|}$",
)
def transfer(a: Tensor, size: tuple[int, int]) -> Tensor:
    """Divide each latent cell’s signed contribution equally among its assigned
    input pixels. Summing over the pixels preserves the contribution.
    """
    gh, gw = a.shape[:2]
    height, width = size
    if not (0 < gh <= height and 0 < gw <= width):
        raise ValueError("the input-to-cell assignment must be surjective")
    iy = torch.arange(height, device=a.device) * gh // height
    ix = torch.arange(width, device=a.device) * gw // width
    cell = iy[:, None] * gw + ix
    counts = cell.flatten().bincount(minlength=gh * gw)
    return a.flatten(0, 1)[cell] / counts[cell].unsqueeze(-1)


@construction(
    "magnitude",
    "MAG",
    "Rational magnitude activation",
    attribution=r"$\mathbb R$",
    expression=r"$|a_i|/(1+|a_i|)$",
)
def rational_magnitude(a: Tensor) -> Tensor:
    """Map a signed term to the paper's bounded magnitude at unit scale."""
    return a.abs() / (1 + a.abs())


@construction(
    "exponential-magnitude",
    "EXPMAG",
    "Exponential magnitude activation",
    expression=r"$1-\exp(-|a_i|/b)$, $b>0$",
)
def magnitude(a: Tensor, *, scale=1.0) -> Tensor:
    """Convert each signed attribution a to bounded relevance 1 − exp(−|a|)."""
    if torch.as_tensor(scale).le(0).any():
        raise ValueError("magnitude requires a positive scale")
    return -torch.expm1(-a.abs() / scale)


@construction(
    "relmap",
    "MAG",
    "Magnitude allocation",
    range=r"$[0,1]$",
    expression=r"$\displaystyle\frac{r_i(x)|b_i(\omega)|}{\sum_{\omega'\in\Omega}|b_i(\omega')|}$",
)
def allocate_relevance(b: Tensor, r: Tensor, *, dims=(0, 1)) -> Tensor:
    """Distribute each concept’s relevance in proportion to absolute pixel contributions.
    A zero field with zero relevance receives a zero allocation.
    """
    mass = b.abs().sum(dim=dims)
    if ((mass == 0) & (r != 0)).any():
        raise ValueError("nonzero relevance needs positive allocation mass")
    return b.abs() * (r / torch.where(mass > 0, mass, 1))


@construction(
    "spatial-sum",
    "SUM",
    "Spatial sum",
    domain=r"$\mathbb R^\Omega$",
    range=r"$\mathbb R$",
    expression=r"$\sum_{\omega\in\Omega}m(\omega)$",
)
def spatial_sum(field: Tensor, *, dims=(0, 1)) -> Tensor:
    """Sum pixel contributions separately for each concept."""
    return field.sum(dim=dims)


@construction(
    "spatial-cap",
    "CAP",
    "Capped spatial sum",
    domain=r"$[0,1]^\Omega$",
    range=r"$[0,1]$",
    expression=r"$\min\{1,\sum_{\omega\in\Omega}m(\omega)\}$",
)
def capped_sum(field: Tensor, *, dims=(0, 1)) -> Tensor:
    """Sum bounded pixel allocations per concept and cap at one."""
    return spatial_sum(field, dims=dims).clamp(max=1)


@construction(
    "spatial-max",
    "MAX",
    "Mask occurrence",
    domain=r"$I^\Omega$",
    range=r"$I$",
    expression=r"$\max_{\omega\in\Omega}m(\omega)$",
)
def spatial_max(field: Tensor, *, dim=None) -> Tensor:
    """Take the strongest field response over the selected positions."""
    return field.amax(dim=dim)


@construction(
    "spatial-mean",
    "MEAN",
    "Mask coverage",
    domain=r"$I^\Omega$",
    range=r"$I$",
    expression=r"$|\Omega|^{-1}\sum_{\omega\in\Omega}m(\omega)$",
)
def spatial_mean(field: Tensor) -> Tensor:
    """Take the mean of a binary mask to report the fraction of marked pixels."""
    return field.mean()


@construction(
    "region-replacement-map",
    "RPL",
    "Region replacement allocation",
    expression=r"$a_i b_i(\omega)/\sum_{\nu} b_i(\nu)$ for the chosen replacement weights, with positive mass required for nonzero targets",
)
@dataclass(frozen=True)
class RegionReplacement:
    """Replace each region with reference pixels. Allocate each target over regions
    in proportion to detector drops or absolute attribution changes, uniformly within a region.
    With include_insertion, also count the response to inserting the region into the reference.
    A nonzero target requires a nonzero response.
    """

    regions: Tensor
    reference: Tensor
    include_insertion: bool = False

    def __post_init__(self):
        if (
            self.regions.ndim != 2
            or not self.regions.numel()
            or self.regions.is_floating_point()
        ):
            raise ValueError("expected an integer region index at each pixel")
        if self.reference.ndim != 3 or self.reference.shape[:2] != self.regions.shape:
            raise ValueError("reference and partition must share an image grid")

    def __call__(
        self, x: Tensor, score: Callable, target: Tensor, *, absolute: bool
    ) -> Tensor:
        if x.shape != self.reference.shape:
            raise ValueError("input and replacement reference must have the same shape")
        original = score(x)
        baseline = score(self.reference) if self.include_insertion else None
        weights = target.new_zeros((*self.regions.shape, len(target)))
        for region in self.regions.unique():
            pixels = self.regions == region
            replaced = torch.where(pixels[..., None], self.reference, x)
            change = original - score(replaced)
            response = change.abs() if absolute else change.clamp_min(0)
            if baseline is not None:
                isolated = torch.where(pixels[..., None], x, self.reference)
                gain = score(isolated) - baseline
                response = response + (gain.abs() if absolute else gain.clamp_min(0))
            weights[pixels] = response / pixels.sum()
        mass = weights.sum(dim=(0, 1))
        if ((mass == 0) & (target != 0)).any():
            raise UndefinedLocalization(
                "nonzero target has no region replacement response"
            )
        return weights * (target / torch.where(mass > 0, mass, 1))

    def concept(self, x, score, target):
        """Return the scalar field of one detector."""
        return self(x, score, target, absolute=False).squeeze(-1)
