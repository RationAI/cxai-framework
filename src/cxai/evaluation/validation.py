"""Sample checks, separate from theorems about a class of realizations."""

from math import sqrt

import torch

from .._cache import shared_computations
from ..components.localization import UndefinedLocalization


def localization_errors(method, inputs):
    """Maximum absolute commutation errors on defined pairs, with support counts."""
    maxima = {}
    missing = {}
    checked = {}
    n = 0

    def check(key, a, b):
        left, right = torch.as_tensor(a), torch.as_tensor(b)
        if left.shape != right.shape:
            raise ValueError(f"{key} has incompatible shapes")
        delta = (left.double() - right.to(left.device).double()).abs().max()
        if not delta.isfinite():
            raise ValueError(f"nonfinite {key} error")
        maxima[key] = max(maxima.get(key, 0.0), float(delta.detach()))
        checked[key] = checked.get(key, 0) + 1

    # Only evaluate a map when the corresponding quantity and readout exist.
    pairs = []
    if method.ell_native and method.sigma_native and method.alpha_native:
        pairs.append(
            (
                "native_maps",
                method.native_maps,
                method.native_scores,
                method.alpha_native,
                True,
            )
        )
    if method.ell and method.sigma and method.alpha:
        pairs.append(
            (
                "concept_maps",
                method.concept_localizations,
                method.presences,
                method.alpha,
                True,
            )
        )
    if method.ell_attr and method.phi and method.alpha_attr:
        pairs.append(
            (
                "attribution_maps",
                method.attribution_localization,
                method.attributions,
                method.alpha_attr,
                False,
            )
        )
    if method.ell_rel and method.alpha_rel and method.has_relevance:
        pairs.append(
            (
                "relevance_maps",
                method.relevance_localization,
                method.relevances,
                method.alpha_rel,
                False,
            )
        )

    for x in inputs:
        n += 1
        with shared_computations(method, x):
            for key, read_map, read_target, aggregate, per_block in pairs:
                try:
                    maps = read_map(x)
                except UndefinedLocalization:
                    missing[key] = missing.get(key, 0) + 1
                    continue
                values = read_target(x)
                if per_block:
                    for i in range(method.k):
                        check(key, aggregate(maps[..., i]), values[i])
                else:
                    check(key, aggregate(maps), values)
            if method.tau is not None and method.phi is not None:
                readout = (
                    method.r_dec if method.r_dec is not None else method.relevances
                )
                check("tau", method.tau(method.attributions(x)), readout(x))
    if not n:
        raise ValueError("empty evaluation sample")
    return dict(inputs=n, max_abs=maxima, checked=checked, undefined=missing)


def heldout_recovery(method, train, test, *, penalty=1.0, features=None):
    """Out-of-sample RMSEs of two ridge heads predicting the same scalar f.

    The train split calibrates the readouts only. A fixed feature transform can
    pool variable-length C. Neither RMSE estimates an unrestricted infimum
    without further assumptions. Their difference is not mutual information.
    """
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if not (0 < penalty < float("inf")):
        raise ValueError("positive finite penalty required")
    if method.sigma is None:
        raise ValueError("choose a bounded activation before fitting presence readouts")

    @torch.no_grad()
    def sample(inputs):
        columns = [[], [], []]
        for x in inputs:
            with shared_computations(method, x):
                C = method.representations(x)
                y = torch.as_tensor(method.predict(x))
                if y.ndim:
                    raise ValueError("select one scalar prediction")
                for col, v in zip(
                    columns, (features(C) if features else C, method.presences(x), y)
                ):
                    col.append(torch.as_tensor(v).detach().cpu().double().flatten())
        if not columns[0]:
            raise ValueError("both calibration and test samples must be nonempty")
        if any(len({v.shape for v in column}) != 1 for column in columns):
            raise ValueError("readouts need fixed width, provide a features transform")
        return [torch.stack(col).numpy() for col in columns]

    X = sample(train)
    Y = sample(test)
    result = dict(calibration=len(X[0]), test=len(Y[0]), penalty=penalty)
    for i, name in enumerate(("representation", "presence")):
        head = make_pipeline(StandardScaler(), Ridge(alpha=penalty, solver="lsqr"))
        head.fit(X[i], X[2].ravel())
        err = head.predict(Y[i]) - Y[2].ravel()
        result[name + "_ridge_rmse"] = sqrt(float((err**2).mean()))
    return result
