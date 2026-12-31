"""Reproducible, fixed-output comparisons on a caller's frozen model."""

import csv
import json
import platform
from collections.abc import Mapping
from dataclasses import asdict
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean

import torch

from cxai.components.localization import image_size

from . import Scope, load_fit, save_fit
from ._cache import shared_computations
from .components.attribution import AffineTerms
from .components.definitions import OnInputs
from .components.dictionaries import PCA, SparseDictionary, Subspaces
from .components.fitting import fit_pca, fit_sparse_autoencoder
from .components.spatial import GAP
from .components.vector import positive_sensitivity
from .evaluation import (
    Guarantee,
    exact_induced_recovery,
    exact_original_recovery,
    exact_reconstruction,
    localization_errors,
)
from .evaluation.metrics import _squared_distance
from .extensions.recipes import AffineAttribution
from .framework import Realization
from .methods import CRAFT, ICE, MCD, TCAV, ResidualSAE


class DictionaryBaseline(Realization):
    """Study baseline with an affine head on a reconstructed state."""

    def __init__(self, model, dictionary):
        super().__init__(
            model=model, autoencoder=dictionary, recipes=(AffineAttribution(),)
        )

    def fit_state(self):
        return self.dictionary.state_dict()

    @classmethod
    def from_fit_state(cls, model, state):
        return cls(model, cls.dictionary_type(**state))


class PCABaseline(DictionaryBaseline):
    dictionary_type = PCA

    @classmethod
    def fit(cls, model, inputs, *, k):
        return cls(model, fit_pca(model.latent(inputs), k))


class SparseBaseline(DictionaryBaseline):
    dictionary_type = SparseDictionary

    @classmethod
    def fit(cls, model, inputs, *, k, **options):
        return cls(model, fit_sparse_autoencoder(model.latent(inputs), k, **options))


# Names in the study configuration. Library callers use the classes directly.
STUDY_METHODS = {
    "ice": ICE,
    "mcd": MCD,
    "craft": CRAFT,
    "tcav": TCAV,
    "residual-sae": ResidualSAE,
    "pca": PCABaseline,
    "sae": SparseBaseline,
}


def _scalar(value):
    v = torch.as_tensor(value, dtype=torch.double).detach()
    if v.ndim or not torch.isfinite(v):
        raise ValueError("the study needs a finite scalar output")
    return float(v)


@torch.no_grad()
def measure(method, samples, *, predict, check_maps=False, tolerance=1e-4):
    """Samples are (stable ID, input) pairs. Verify the reference model on every input."""
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid absolute tolerance")
    rows = []
    seen = set()
    certificates = dict(
        exact_reconstruction=exact_reconstruction(method),
        exact_induced_recovery=exact_induced_recovery(method),
        exact_original_recovery=exact_original_recovery(method),
    )
    # Ad hoc realizations and declared subclasses carry the same fitted operations.
    has_residual_term = (
        isinstance(getattr(method, "dictionary", None), Subspaces)
        and isinstance(method.phi, AffineTerms)
        and certificates["exact_induced_recovery"] is Guarantee.GUARANTEED
    )
    tests_sensitivity = (
        isinstance(method.r, OnInputs) and method.r.apply is positive_sensitivity
    )
    for identifier, x in samples:
        if identifier is None or identifier == "" or identifier in seen:
            raise ValueError("unique sample IDs required")
        seen.add(identifier)
        original = _scalar(predict(x))
        with shared_computations(method, x):
            f = _scalar(method.predict(x))
            if abs(original - f) > tolerance:
                raise ValueError(
                    f"{identifier}: selected model output differs from decomposition"
                )
            row = dict(id=identifier, reference=original, f=f)
            # Use the same state and encoding for the scores and the error norms.
            z = method.latent(x)
            v = method.representations(x)
            if method.D:
                reconstructed = method.D(v)
                induced = _scalar(method.g(reconstructed))
                row.update(
                    f_A=induced,
                    RE=sqrt(_squared_distance(z, reconstructed)),
                    FE=abs(f - induced),
                )
                if isinstance(method.g, GAP):
                    constant = _scalar(method.g.weight.double().norm()) / sqrt(
                        z.shape[0] * z.shape[1]
                    )
                    row["FE_bound"] = constant * row["RE"]
                    row["FE_excess"] = max(0.0, row["FE"] - row["FE_bound"])
            if method.phi and method.rho:
                terms = method.phi(v)
                recovered = _scalar(method.rho(terms))
                row.update(recovered=recovered, ARE_f=abs(f - recovered))
                if isinstance(terms, torch.Tensor) and terms.ndim == 1:
                    row.update(
                        {
                            f"term_{i}": value
                            for i, value in enumerate(terms.detach().cpu().tolist())
                        }
                    )
                if method.D:
                    row["ARE_f_A"] = abs(induced - recovered)
                    row["ARE_f_bound"] = row["FE"] + row["ARE_f_A"]
                    row["ARE_f_excess"] = max(0.0, row["ARE_f"] - row["ARE_f_bound"])
                if has_residual_term:
                    # Only the residual summand is suppressed. Preserve the intercept.
                    residual = _scalar(terms[-1])
                    row.update(
                        residual=residual,
                        without_residual=recovered - residual,
                        error_without_residual=abs(f - (recovered - residual)),
                    )
            if tests_sensitivity:
                row.update(
                    {
                        f"positive_{i}": float(value)
                        for i, value in enumerate(method.relevances(x))
                    }
                )
        if check_maps:
            maps = localization_errors(method, [x])
            row.update({"map_" + k: v for k, v in maps["max_abs"].items()})
            if maps["undefined"]:
                raise ValueError(f"{identifier}: undefined maps {maps['undefined']}")
        if any(not isfinite(v) for k, v in row.items() if k != "id"):
            raise ValueError(f"nonfinite measurement for {identifier}")
        rows.append(row)
    if not rows:
        raise ValueError("test sample is empty")
    errors = {
        k: sqrt(mean(row[k] ** 2 for row in rows))
        for k in ("RE", "FE", "ARE_f", "ARE_f_A", "error_without_residual")
        if k in rows[0]
    }
    checks = {
        "exact_induced_recovery": "ARE_f_A",
        "exact_original_recovery": "ARE_f",
        "exact_reconstruction": "RE",
    }
    deviations = {
        name: max(row[k] for row in rows)
        for name, k in checks.items()
        if certificates[name] is Guarantee.GUARANTEED
    }
    deviations.update(
        {k: max(row[k] for row in rows) for k in rows[0] if k.endswith("_excess")}
    )
    maps = {k: max(row[k] for row in rows) for k in rows[0] if k.startswith("map_")}
    fractions = {
        k: mean(row[k] for row in rows) for k in rows[0] if k.startswith("positive_")
    }
    return dict(
        n=len(rows),
        blocks=method.k,
        rmse=errors,
        bounds={
            k: sqrt(mean(row[k] ** 2 for row in rows))
            for k in rows[0]
            if k.endswith("_bound")
        },
        guarantees={name: status.value for name, status in certificates.items()},
        max_deviation=deviations,
        map_max_abs=maps,
        positive_fractions=fractions,
        tolerance=tolerance,
        above_tolerance=[k for k, v in (deviations | maps).items() if v > tolerance],
    ), rows


def _csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def run_study(
    model,
    *,
    scope: Scope,
    predict,
    train,
    test,
    recipes,
    output,
    seed=13,
    annotations=None,
    reuse=None,
    check_maps=False,
    tolerance=1e-4,
    ice_presence=None,
    calibration=None,
    penalty=1.0,
    crops=None,
):
    """Fit on disjoint identifiers and evaluate each method on the same held-out inputs.

    train and test must be reusable mappings (lazy __getitem__ is fine).
    Each recipe maps a fit name to its fitting keyword arguments. CRAFT takes a separate
    mapping of prepared training crops. Keep calibration separate for ridge readouts.
    """
    import numpy as np
    import scipy
    import sklearn

    if not train or not test or not recipes or set(train) & set(test):
        raise ValueError("provide nonempty methods and disjoint train and test IDs")
    if any(not isinstance(x, Mapping) for x in (train, test, recipes)):
        raise TypeError("expected reusable train, test and recipe mappings")
    if ice_presence and (
        "ice" not in recipes or ice_presence not in ("mean", "max", "native")
    ):
        raise ValueError("choose mean, max or native with the ICE recipe")
    if calibration is not None and (
        not calibration
        or set(calibration) & (set(train) | set(test))
        or not (ice_presence or "tcav" in recipes)
    ):
        raise ValueError(
            "use a disjoint calibration set with an ICE activation or TCAV"
        )
    if "craft" in recipes and (
        not crops or set(crops) & (set(test) | set(calibration or {}))
    ):
        raise ValueError("supply CRAFT crops from the training set only")
    if set(recipes) - STUDY_METHODS.keys():
        raise ValueError("unknown or incompatible study recipe")
    if "tcav" in recipes and (annotations is None or set(annotations) != set(train)):
        raise ValueError("TCAV needs one annotation per training ID")
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        scope=asdict(scope),
        seed=seed,
        recipes=recipes,
        train=list(train),
        test=list(test),
        python=platform.python_version(),
        torch=torch.__version__,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        tolerance=tolerance,
        check_maps=check_maps,
    )
    metadata.update(
        ice_presence=ice_presence,
        calibration=list(calibration or {}),
        penalty=penalty,
        crops=list(crops or {}),
    )
    if annotations is not None:
        metadata["annotations"] = [
            torch.as_tensor(annotations[k]).tolist() for k in train
        ]
    if reuse is not None:
        previous = json.loads((Path(reuse) / "manifest.json").read_text())
        for key in ["scope", "seed", "recipes", "train", "annotations", "crops"]:
            if previous.get(key) != metadata.get(key):
                raise ValueError(f"fit mismatch in {key}")
        metadata["reuse"] = str(reuse)
    (out / "manifest.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    results = {}
    table = []
    for name, kwargs in recipes.items():
        params = dict(kwargs)
        if name == "tcav":
            params["labels"] = metadata["annotations"]
        if name in {"ice", "mcd", "craft", "sae", "residual-sae"}:
            params.setdefault("seed", seed)
        if reuse is None:
            method = STUDY_METHODS[name].fit(
                model, (crops if name == "craft" else train).values(), **params
            )
        else:
            with torch.no_grad():
                device = model.h(test[next(iter(test))]).device
            method = load_fit(
                STUDY_METHODS[name],
                Path(reuse) / (name + ".pt"),
                model,
                scope=scope,
                device=device,
            )
        save_fit(method, out / (name + ".pt"), scope=scope)
        if name == "ice" and ice_presence:
            from .components.spatial import spatial_max, spatial_mean
            from .extensions.recipes import FromLocalization, RescaleNativeActivation

            if ice_presence == "native":
                method = method.extend(RescaleNativeActivation())
            else:
                size = tuple(image_size(method, next(iter(train.values()))))
                read = spatial_mean if ice_presence == "mean" else spatial_max
                method = method.extend(FromLocalization(read, size))
        result, rows = measure(
            method,
            test.items(),
            predict=predict,
            check_maps=check_maps,
            tolerance=tolerance,
        )
        if calibration is not None and method.sigma:
            from .evaluation import heldout_recovery

            result["readouts"] = heldout_recovery(
                method, calibration.values(), test.values(), penalty=penalty
            )
        results[name] = result
        _csv(out / (name + ".csv"), rows)
        table.append(
            dict(
                method=name,
                n=len(test),
                blocks=method.k,
                **result["rmse"],
                **result["bounds"],
                **result.get("readouts", {}),
            )
        )
    _csv(out / "summary.csv", table)
    (out / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    tex = [
        r"\begin{tabular}{lrrrrr}",
        r"Method & $k$ & RE & FE & $\mathrm{ARE}_f$ & $\mathrm{ARE}_{f_A}$\\",
    ]
    for entry in table:
        values = [
            f"{entry[k]:.4g}" if k in entry else "---"
            for k in ("RE", "FE", "ARE_f", "ARE_f_A")
        ]
        tex.append(
            " & ".join([entry["method"].upper(), str(entry["blocks"]), *values]) + r"\\"
        )
    (out / "summary.tex").write_text("\n".join(tex + [r"\end{tabular}"]) + "\n")
    return results
