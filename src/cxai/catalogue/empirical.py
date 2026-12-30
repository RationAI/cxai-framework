"""Uniform empirical distances and recovery heads over a finite sample."""

from collections.abc import Callable

import torch
from torch import Tensor

from .definitions import construction


@construction(
    "rmse",
    "RMSE",
    "Root mean square error",
    expression=r"$\bigl(n^{-1}\sum_{j=1}^n\|u(x_j)-u'(x_j)\|^2\bigr)^{1/2}$",
)
def rmse(actual: Tensor, predicted: Tensor) -> float:
    """Root mean squared Euclidean distance across the supplied observations."""
    diff = (actual - predicted).reshape(len(actual), -1)
    return float(diff.square().sum(dim=1).mean().sqrt())


@construction(
    "label",
    "LABEL",
    "Label disagreement",
    expression=r"$n^{-1}\sum_{j=1}^n\mathbf1\{u(x_j)\ne u'(x_j)\}$",
)
def disagreement(actual: Tensor, predicted: Tensor) -> float:
    """Fraction of mismatched scalar decisions on the supplied sample."""
    return float((actual != predicted).to(torch.float64).mean())


def optimal_predictions(blocks: Tensor, targets: Tensor, readout: Callable) -> Tensor:
    """Unrestricted empirical heads: one optimum per distinct observed input."""
    _, group = blocks.reshape(len(blocks), -1).unique(dim=0, return_inverse=True)
    return torch.stack(
        [readout(targets[group == i]) for i in range(int(group.max()) + 1)]
    )[group]


@construction(
    "mae",
    "MAE",
    "Mean absolute error",
    expression=r"$n^{-1}\sum_j|u_j-v_j|$",
)
def mae(actual, predicted):
    """Mean absolute difference between scalar predictions."""
    return (actual - predicted).abs().mean()


@construction(
    "maximum-absolute",
    "MAXAE",
    "Maximum absolute error",
    expression=r"$\max_j|u_j-v_j|$",
)
def max_error(actual, predicted):
    """Largest absolute difference between scalar predictions."""
    return (actual - predicted).abs().max()


@construction(
    "total-variation",
    "TV",
    "Mean total variation",
    expression=r"$(2n)^{-1}\sum_{j=1}^n\|u(x_j)-u'(x_j)\|_1$",
)
def total_variation(actual, predicted):
    """Empirical mean of half the L1 distance between categorical distributions."""
    return 0.5 * (actual - predicted).abs().sum(-1).mean()
