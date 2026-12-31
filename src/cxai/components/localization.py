"""Localization from an individual concept block and aggregation of its map."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar


class UndefinedLocalization(ValueError):
    """The localization rule has no value on this input."""


def image_size(method, x):
    """Use the extractor layout to identify an image's height and width."""
    extractor = getattr(method.h, "extract", method.h)
    return x.shape[-2:] if getattr(extractor, "channels_first", False) else x.shape[:2]


def check_grid(method, x, display):
    size = getattr(display, "size", None)
    if isinstance(size, tuple) and tuple(image_size(method, x)) != size:
        raise ValueError("input does not match the fixed localization grid")


V = TypeVar("V")
Field = TypeVar("Field")


@dataclass(frozen=True)
class ActivationFromLocalization(Generic[V, Field]):
    """Apply the chosen aggregator to the localization displayed from one representation."""

    display: Callable[[V], Field]
    aggregate: Callable[[Field], float]

    def validate_input(self, method, x):
        check_grid(method, x, self.display)

    def __call__(self, v: V, i: int | None = None) -> float:
        # The same rule applies to each concept's block.
        return self.aggregate(self.display(v))


@dataclass(frozen=True)
class BlockDisplay:
    """A map computed entirely from a single concept block."""

    apply: Callable
    method: object = None

    def __call__(self, x, i):
        return self.apply(self.method._blocks(x)[i])


class ImageDisplay(BlockDisplay):
    """Align one block with the input grid at fixed image size."""

    def __call__(self, x, i):
        return self.apply(self.method._blocks(x)[i], image_size(self.method, x))


class AlignedDisplay(ImageDisplay):
    """The alignment must additionally be specified for the chosen patch grid."""


@dataclass(frozen=True)
class ThresholdDisplay(ImageDisplay):
    """Use one fixed threshold per concept, optionally on the logit scale."""

    levels: object = None

    def __call__(self, x, i):
        v = self.method._blocks(x)[i]
        size = image_size(self.method, x)
        if self.levels is None:
            return self.apply(v.logit(), size, 0.0)
        return self.apply(v, size, self.levels[i])


@dataclass(frozen=True)
class Aggregate:
    """Apply a field aggregator directly to a concept block."""

    apply: Callable

    def __call__(self, v, i):
        return self.apply(v)
