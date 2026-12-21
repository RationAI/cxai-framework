"""Attribution semantics and score formatting shared by writers and reporters."""

from dataclasses import dataclass
from math import isfinite

Scores = tuple[float, ...]


@dataclass(frozen=True)
class Rule:
    """Fixed interpretation of one attribution per target. None denotes a minimum."""

    targets: tuple[str, ...]
    bias: float | None = 0.0

    def __post_init__(self):
        if not self.targets or len(set(self.targets)) != len(self.targets):
            raise ValueError("Provide distinct score targets")
        if self.bias is not None and not isfinite(self.bias):
            raise ValueError("The reference must be finite")

    def semantics(self):
        if self.bias is None:
            return "The lowest rule value sets the score. Tied minima limit it jointly."
        return "Signed contributions add to a baseline. Positive raises the score, negative lowers it."

    def format(self, values: Scores, *, signed=False):
        if len(values) != len(self.targets) or not all(map(isfinite, values)):
            raise ValueError("Expected one finite value per target")
        return " · ".join(
            f"{target} {number(v, signed)}"
            for target, v in zip(self.targets, values, strict=True)
        )


def number(value, signed=False):
    if abs(value) < 1e-10:
        return "0"
    digits = ".3f" if abs(value) >= 0.001 else ".3g"
    return format(value, ("+" if signed else "") + digits).removesuffix(".000")
