"""Uniform empirical distances and recovery heads over a finite sample."""

from collections.abc import Callable

import torch
from torch import Tensor


def rmse(actual: Tensor, predicted: Tensor) -> float:
    diff = (actual - predicted).reshape(len(actual), -1)
    return float(diff.square().sum(dim=1).mean().sqrt())


def disagreement(actual: Tensor, predicted: Tensor) -> float:
    return float((actual != predicted).to(torch.float64).mean())


def optimal_predictions(blocks: Tensor, targets: Tensor, readout: Callable) -> Tensor:
    """Unrestricted empirical heads: one optimum per distinct observed input."""
    _, group = blocks.reshape(len(blocks), -1).unique(dim=0, return_inverse=True)
    return torch.stack(
        [readout(targets[group == i]) for i in range(int(group.max()) + 1)]
    )[group]
