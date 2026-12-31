"""Fit and persist concept components independently of a frozen network."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class Scope:
    """Identify a fixed predictor, cut and scalar output, even for one token."""

    model: str
    layer: str
    target: str

    def __post_init__(self):
        if not all(
            isinstance(s, str) and s.strip()
            for s in (self.model, self.layer, self.target)
        ):
            raise ValueError("specify model, layer and target as nonempty strings")


def save_fit(method, path, *, scope: Scope):
    """Save only fitted parameters. Reapply extensions after loading."""
    if method.extended:
        raise ValueError("save the base realization before extending it")
    torch.save(
        dict(
            scope=asdict(scope), method=type(method).__name__, state=method.fit_state()
        ),
        Path(path),
    )


def load_fit(cls, path, model, *, scope: Scope, device="cpu"):
    """Restore parameters for an explicit method class and a frozen model."""
    record = torch.load(path, map_location=device, weights_only=True)
    if record["scope"] != asdict(scope):
        raise ValueError("model, layer or target mismatch")
    if record["method"] != cls.__name__:
        raise ValueError(f"expected {cls.__name__}, found {record['method']}")
    return cls.from_fit_state(model, record["state"])
