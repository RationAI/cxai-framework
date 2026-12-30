"""Sample checks, separate from theorems about a class of realizations."""

from math import sqrt

import torch

from ..explanation import explain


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

    for x in inputs:
        n += 1
        data = explain(method, x, allow_undefined_maps=True)
        for key in data.undefined_maps:
            missing[key] = missing.get(key, 0) + 1
        for native, aggregate in ((True, method.alpha_native), (False, method.alpha)):
            if aggregate is None:
                continue
            maps, values = (
                ("native_maps", "native_scores") if native else ("concept_maps", "c")
            )
            if maps in data and values in data:
                for i in range(method.k):
                    check(maps, aggregate(data[maps][..., i]), data[values][i])
        if method.alpha_attr and "attribution_maps" in data and "phi" in data:
            check(
                "attribution_maps",
                method.alpha_attr(data["attribution_maps"]),
                data["phi"],
            )
        if method.alpha_rel and "relevance_maps" in data and "r" in data:
            check("relevance_maps", method.alpha_rel(data["relevance_maps"]), data["r"])
        readout = data.get("r_dec", data.get("r"))
        if method.tau and "phi" in data and readout is not None:
            check("tau", method.tau(data["phi"]), readout)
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
    from .._cache import shared_computations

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
