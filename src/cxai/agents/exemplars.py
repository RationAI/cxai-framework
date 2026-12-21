"""Name concept blocks from a reference set, independently of verbalization."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import torch

from .._cache import shared_computations
from ..explanation import UndefinedLocalization


@dataclass(frozen=True)
class Example:
    """One reference, its scalar score and the matching part of its localization."""

    key: str
    score: float
    weights: torch.Tensor


@dataclass(frozen=True)
class ExemplarName:
    label: str | None
    examples: tuple[Example, ...]


def name_concepts(
    method,
    references: Mapping,
    namer: Callable[[tuple[Example, ...]], str],
    *,
    route: Literal["presence", "attribution"] = "presence",
    top_k: int = 3,
) -> tuple[ExemplarName, ...]:
    """Make one independent naming call per supported block of a fixed realization.

    Presence uses c and its concept localization. Attribution uses |phi| and
    pixels of the same sign as phi, keeping the sign of the strongest example
    fixed across references. Ties within a sign use reference order. No positive spatial
    evidence means no call and no label. The naming function determines how
    to display the original input at each key, including for non-image domains.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if route == "presence":
        sigma = method.inventory()["sigma"]
        ell = method.inventory()["ell"]
        if not sigma or sigma.native_scale or not ell or ell.native_scale:
            raise ValueError(
                "presence naming requires bounded presence and concept localization"
            )
        scores, maps = method.presences, method.concept_localizations
    elif route == "attribution":
        if method.phi is None or method.ell_attr is None:
            raise ValueError(
                "attribution naming requires attribution and its localization"
            )
        scores, maps = method.attributions, method.attribution_localization
    else:
        raise ValueError("choose presence or attribution")

    # Retain at most top_k exemplars of either sign per block, even on large datasets.
    candidates = [{1: [], -1: []} for _ in range(method.k)]
    for key, x in references.items():
        with shared_computations(method, x):
            vector = torch.as_tensor(scores(x)).detach()
            try:
                field = torch.as_tensor(maps(x)).detach()
            except UndefinedLocalization:
                continue
        if vector.shape != (method.k,) or field.ndim < 2 or field.shape[-1] != method.k:
            raise ValueError("expected scalar scores and one spatial field per concept")
        if not vector.isfinite().all() or not field.isfinite().all():
            raise ValueError("scores and maps must be finite")
        for i, value in enumerate(vector.tolist()):
            if value == 0:
                continue
            sign = 1 if value > 0 else -1
            weights = (sign * field[..., i]).clamp_min(0)
            if not weights.any():
                continue
            group = candidates[i][sign]
            group.append(Example(key, float(value), weights.cpu()))
            group.sort(key=lambda e: abs(e.score), reverse=True)
            del group[top_k:]

    def name(groups):
        # On an equal absolute score prefer supporting evidence.
        examples = tuple(
            max(groups.values(), key=lambda g: abs(g[0].score) if g else 0)
        )
        return ExemplarName(namer(examples) if examples else None, examples)

    return tuple(name(groups) for groups in candidates)


def localized_crop(rgb: torch.Tensor, example: Example) -> torch.Tensor:
    """Crop around locations with at least half the peak weight.

    RGB values must be in [0, 1] on the same pixel grid. Desaturate the context
    without changing the color of the most active pixels.
    """
    w = example.weights.float().cpu()
    if w.ndim != 2 or rgb.shape != (*w.shape, 3):
        raise ValueError(
            "provide an H × W × 3 display image aligned with the localization"
        )
    if not w.any() or not rgb.isfinite().all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("expected nonempty evidence and RGB in [0, 1]")
    w = w / w.max()
    active = (w >= 0.5).nonzero()
    lo = active.amin(0)
    hi = active.amax(0) + 1
    margin = max(2, int((hi - lo).min() * 0.45))
    y, x = (lo - margin).clamp_min(0).tolist()
    bottom, right = (hi + margin).tolist()
    crop = rgb.detach().cpu()[y:bottom, x:right]
    context = 0.75 + 0.25 * crop.mean(-1, keepdim=True)
    return torch.lerp(context, crop, w[y:bottom, x:right, None].to(crop))


def block_name(i, label):
    """Keep distinct identities even for duplicate, missing or ambiguous names."""
    name = label.strip().removesuffix(".") if label else ""
    return f"Block {i+1} “{name}”" if name else f"Block {i+1}"
