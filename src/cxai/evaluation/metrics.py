"""Empirical recovery errors and leakage on a finite sample."""

from collections.abc import Callable
from math import sqrt
from typing import TYPE_CHECKING, TypeVar

import torch

from cxai.framework import W, X, Y, Z

if TYPE_CHECKING:
    from cxai.framework import Realization

Error = TypeVar("Error")


def attribution_recovery_error(
    method: "Realization[X, Z, Y, W]",
    distance: Callable[[Callable[[X], Y], Callable[[X], Y]], Error],
    *,
    induced: bool = False,
    output_index: int | None = None,
) -> Error:
    """Compare the fixed recovery with the original or induced prediction.

    The distance takes two functions on inputs. Select output_index when
    the recovery is scalar and the prediction is vector-valued.
    """
    if method.phi is None or method.rho is None:
        raise ValueError("attribution recovery requires phi and rho")
    if induced and method.D is None:
        raise ValueError("the induced prediction requires a decoder")
    predict = method.induced_predict if induced else method.predict
    if output_index is None:
        return distance(predict, method.recover_from_attributions)
    return distance(
        lambda x: predict(x)[output_index], method.recover_from_attributions
    )


def _squared_distance(a, b):
    if isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise ValueError("state lengths differ")
        return sum(_squared_distance(x, y) for x, y in zip(a, b))
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    if a.shape != b.shape:
        raise ValueError("recovery requires matching shapes")
    return float((a.detach().double() - b.detach().double()).square().sum())


def evaluate(method, inputs, *, output_index: int | None = None):
    """Root mean squared Euclidean errors, weighting each input equally.

    RE uses the full latent signal. FE uses the whole selected model output.
    For scalar recovery from a vector output, select the same coordinate of
    each prediction with output_index. FE_target uses that same coordinate.
    """
    totals = {}
    n = 0
    for x in inputs:
        n += 1
        z = method.latent(x)
        f = method.g(z)
        w = method.representations_from_state(z)

        def record(key, a, b):
            totals[key] = totals.get(key, 0.0) + _squared_distance(a, b)

        if method.D is not None:
            reconstructed = method.D(w)
            induced = method.g(reconstructed)
            record("RE", z, reconstructed)
            record("FE", f, induced)
            if output_index is not None:
                record("FE_target", f[output_index], induced[output_index])
        if method.rho is not None and method.phi is not None:
            recovered = method.rho(method.phi(w))
            if (
                output_index is None
                and (isinstance(f, (tuple, list)) or getattr(f, "ndim", 0) > 0)
                and not isinstance(recovered, (tuple, list))
                and getattr(recovered, "ndim", 0) == 0
            ):
                raise ValueError(
                    "specify output_index to compare scalar recovery with a vector prediction"
                )
            record("ARE_f", f if output_index is None else f[output_index], recovered)
            if method.D is not None:
                record(
                    "ARE_f_A",
                    induced if output_index is None else induced[output_index],
                    recovered,
                )
    if not n:
        raise ValueError("at least one evaluation example is required")
    return {key: sqrt(total / n) for key, total in totals.items()}


def completeness(representations, presences, targets):
    """Exact empirical RCE/PCE for scalar outputs and unrestricted squared-loss readouts.

    Report I(f;C | c) in bits for the empirical distribution on these rows.
    Exact duplicates define the partitions, including for the scalar target.
    Equality of the two RMSEs implies zero leakage only for binary targets.
    """
    f = torch.as_tensor(targets).detach().cpu().double()
    if f.ndim != 1 or not len(f) or not f.isfinite().all():
        raise ValueError("expected a nonempty vector of finite scores")

    def partition(values):
        matrix = torch.as_tensor(values).detach().cpu()
        if (
            matrix.ndim < 1
            or len(matrix) != len(f)
            or not matrix.numel()
            or not matrix.isfinite().all()
        ):
            raise ValueError("one finite, nonempty row per target required")
        return matrix.reshape(len(f), -1).unique(dim=0, return_inverse=True)[1]

    if (
        not torch.as_tensor(presences)
        .ge(0)
        .logical_and(torch.as_tensor(presences).le(1))
        .all()
    ):
        raise ValueError("presences must lie in [0, 1]")
    C, c = partition(representations), partition(presences)
    if torch.stack([C, c], 1).unique(dim=0).size(0) != C.unique().numel():
        raise ValueError("presences must be functions of the representations")

    def optimal(groups):
        return (groups.bincount(weights=f) / groups.bincount())[groups]

    a, b = optimal(C), optimal(c)
    result = {
        "RCE": float((a - f).square().mean().sqrt()),
        "PCE": float((b - f).square().mean().sqrt()),
    }
    # Since c is a function of C, I(f;C|c) = H(f|c) - H(f|C).
    labels = partition(f)

    def conditional_entropy(groups):
        joint = partition(torch.stack((groups, labels), dim=1))
        probability = joint.bincount()[joint].double() / groups.bincount()[groups]
        return -probability.log2().mean()

    result["leakage_bits"] = float(conditional_entropy(c) - conditional_entropy(C))
    return result
