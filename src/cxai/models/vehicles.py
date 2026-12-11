"""Three decompositions of the same vehicle classifier and its pixel propagation rule."""

from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.catalogue.channels import AffineHead
from cxai.catalogue.spatial import GAP
from cxai.datasets.vehicles import COLORS, CONCEPTS, DTYPE, X
from cxai.framework import Decomposition

Z: TypeAlias = Annotated[Tensor, "3 × 3 spatial grid with four feature channels"]
PartVector: TypeAlias = Annotated[Tensor, "one scalar per named vehicle part"]
Y: TypeAlias = Annotated[Tensor, "one selected class logit, scalar ()"]


def _pixel_hits(x: Tensor) -> Tensor:
    """Spatially local color detectors, grouped by the same cells as the forward pass."""
    if not x.is_floating_point():
        raise ValueError("use floating-point RGB pixels in [0, 1]")
    height, width, channels = x.shape
    if channels != 3 or height % 3 or width % 3 or min(height, width) < 3:
        raise ValueError("expected an RGB image on a grid divisible into 3 × 3 cells")
    colors = x.new_tensor(COLORS) / 255
    hits = (x[..., None, :] == colors).all(-1)
    return hits.reshape(3, height // 3, 3, width // 3, len(COLORS))


def part_field(x: Tensor) -> Tensor:
    """Detect colored parts in RGB pixels, then max-pool within the nine cells."""
    return _pixel_hits(x).any(dim=(1, 3)).to(DTYPE)


# Rows are wheels, pedals, helmet and basket. Column 2 mixes three parts.
PART_MIX = torch.tensor(
    [[4.5, 4.5, 0, 0], [0, 18, 0, 0], [0, 4.5, 4.5, 0], [0, 0, 0, 9]], dtype=DTYPE
)
CLASS_WEIGHTS = torch.tensor([[3, 0, 0, 2], [1, 0, 6, 0]], dtype=DTYPE)
PART_NAMES = (*CONCEPTS, "Basket")
CHANNEL_NAMES = ("Wheels", "Mixed parts", "Helmet", "Basket")


def spatial_features(x: X) -> Z:
    """The four spatial channels of the shared classifier."""
    parts = part_field(x)
    return parts @ PART_MIX.to(parts)


def spatial_model(y: int) -> Decomposition[X, Z, Y]:
    """The spatial decomposition uses global average pooling and the selected class head."""
    return Decomposition(spatial_features, GAP(CLASS_WEIGHTS[y], 0))


def concept_logit_model(y: int) -> Decomposition[X, PartVector, Y]:
    """Use one signed logit per part. Inverting the coding recovers the original score."""
    head = spatial_model(y).g

    def h(x: X) -> PartVector:
        return 2 * part_field(x).sum(dim=(0, 1)) - 1

    weights = PART_MIX @ head.weight / 18
    g = AffineHead(weights, weights.sum().item() + head.bias)
    return Decomposition(h, g)


def pooled_part_model(y: int) -> Decomposition[X, PartVector, Y]:
    """Express the same predictor on the four scaled, pooled part responses."""
    scales = PART_MIX.amax(dim=1)
    head = spatial_model(y).g
    weights = (PART_MIX / scales[:, None]) @ head.weight

    def h(x: X) -> PartVector:
        return part_field(x).mean(dim=(0, 1)) * scales

    return Decomposition(h, AffineHead(weights, head.bias))


def propagate_to_rgb(x: X, channel_terms: Z) -> Tensor:
    """Backpropagate through part mixing, binary max pooling, and pixel-local detection."""
    hits = _pixel_hits(x)
    counts = hits.sum(dim=(1, 3))
    parts = (counts > 0).to(channel_terms)
    terms = parts[..., None] * PART_MIX.to(channel_terms)
    total = terms.sum(dim=-2, keepdim=True)
    part_shares = terms / torch.where(total != 0, total, 1)
    part_terms = (part_shares * channel_terms.unsqueeze(-2)).sum(-1)
    # Share a max-pool seed among matching pixels tied at one.
    pixel_terms = hits * (part_terms / counts.clamp_min(1))[:, None, :, None, :]
    pixels = pixel_terms.sum(-1).reshape(x.shape[:2])
    # Each equality detector uses one RGB triplet. Split within that pixel equally.
    return pixels[..., None].expand_as(x) / 3
