"""Uniform empirical distances and recovery heads over a finite sample."""

from collections.abc import Callable

import torch
from torch import Tensor

from .definitions import construction


@construction("rmse", "RMSE", "Root mean square error")
def rmse(actual: Tensor, predicted: Tensor) -> float:
    """Root mean squared Euclidean distance across the supplied observations."""
    diff = (actual - predicted).reshape(len(actual), -1)
    return float(diff.square().sum(dim=1).mean().sqrt())


@construction("label", "LABEL", "Label disagreement")
def disagreement(actual: Tensor, predicted: Tensor) -> float:
    """Fraction of mismatched scalar decisions on the supplied sample."""
    return float((actual != predicted).to(torch.float64).mean())


def optimal_predictions(blocks: Tensor, targets: Tensor, readout: Callable) -> Tensor:
    """Unrestricted empirical heads: one optimum per distinct observed input."""
    _, group = blocks.reshape(len(blocks), -1).unique(dim=0, return_inverse=True)
    return torch.stack(
        [readout(targets[group == i]) for i in range(int(group.max()) + 1)]
    )[group]


@construction("mae", "MAE", "Mean absolute error")
def mae(actual, predicted):
    """Mean absolute difference between scalar predictions."""
    return (actual - predicted).abs().mean()


@construction("maximum-absolute", "MAXAE", "Maximum absolute error")
def max_error(actual, predicted):
    """Largest absolute difference between scalar predictions."""
    return (actual - predicted).abs().max()


@construction("total-variation", "TV", "Mean total variation")
def total_variation(actual, predicted):
    """Empirical mean of half the L1 distance between categorical distributions."""
    return 0.5 * (actual - predicted).abs().sum(-1).mean()
