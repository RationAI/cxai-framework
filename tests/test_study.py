"""Small independent models for the same path used with real checkpoints."""

import json

import pytest
import torch
from torch import nn

from cxai import (
    Scope,
    decompose,
    evaluate,
    heldout_recovery,
    load_fit,
    localization_errors,
    save_fit,
    token_model,
)
from cxai.components import magnitude, spatial_mean
from cxai.extensions.recipes import (
    CellContributions,
    FromLocalization,
    PixelRelevance,
    RelevanceFromAttribution,
)
from cxai.methods import CRAFT, ICE, ResidualSAE
from cxai.study import PCABaseline, measure, run_study


@pytest.fixture
def study():
    with torch.random.fork_rng():
        torch.manual_seed(177)
        features = nn.Sequential(nn.Conv2d(3, 6, 1), nn.Softplus()).eval()
        head = nn.Linear(6, 2).eval()
        images = torch.randn(18, 3, 5, 4)
    model = decompose(features, classifier=head, target=1)

    def predict(x):
        return head(features(x[None]).mean((2, 3)))[0, 1]

    def split(lo, hi):
        return {str(i): images[i] for i in range(lo, hi)}

    return dict(
        model=model,
        scope=Scope("model", "features", "1"),
        predict=predict,
        train=split(0, 10),
        test=split(15, 18),
        calibration=split(10, 15),
    )


def test_image_experiment_and_reload(study, tmp_path):
    recipes = dict(
        ice=dict(k=2),
        mcd=dict(k=2),
        craft=dict(k=2),
        tcav={},
        sae=dict(k=2, steps=4),
        pca=dict(k=2),
    )
    options = dict(
        **study,
        recipes=recipes,
        annotations={k: int(k) % 2 for k in study["train"]},
        crops={k: x[:, :3, :3] for k, x in study["train"].items()},
        ice_presence="mean",
        check_maps=True,
    )
    results = run_study(**options, output=tmp_path / "a")
    assert not any(v["above_tolerance"] for v in results.values())
    assert results["ice"]["map_max_abs"] == {"map_concept_maps": 0.0}
    assert results["ice"]["readouts"]["calibration"] == 5
    assert results["tcav"]["rmse"] == {}
    assert results["tcav"]["positive_fractions"]["positive_0"] in {0.0, 1.0}
    assert results["mcd"]["blocks"] == 3
    assert results["ice"]["rmse"]["FE"] <= results["ice"]["bounds"]["FE_bound"] + 1e-5
    assert (
        results["ice"]["rmse"]["ARE_f"]
        <= results["ice"]["bounds"]["ARE_f_bound"] + 1e-5
    )
    craft = load_fit(
        CRAFT, tmp_path / "a" / "craft.pt", study["model"], scope=study["scope"]
    )
    x = next(iter(study["test"].values()))
    assert craft.concept_localizations(x).shape == (5, 4, 2)
    assert results["mcd"]["rmse"]["ARE_f"] < 1e-5
    assert "ARE_f_A" not in results["craft"]["rmse"]
    replay = run_study(**options, output=tmp_path / "b", reuse=tmp_path / "a")
    assert replay == results
    assert json.loads((tmp_path / "b/summary.json").read_text()) == results
    for name in ("summary.csv", "summary.tex", "mcd.csv"):
        assert (tmp_path / "a" / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes()
    with pytest.raises(ValueError, match="fit mismatch"):
        run_study(**options, seed=8, output=tmp_path / "bad", reuse=tmp_path / "a")


def test_native_activation_and_map_extension(study, tmp_path):
    model = study["model"]
    m = ICE.fit(model, study["train"].values(), k=2)
    xs = study["test"].values()
    with pytest.raises(ValueError, match="bounded"):
        heldout_recovery(m, study["calibration"].values(), xs)
    extension = m.extend(
        FromLocalization(spatial_mean, (5, 4)),
        RelevanceFromAttribution(magnitude),
        CellContributions(),
        PixelRelevance(),
    )
    maps = localization_errors(extension, xs)
    assert set(maps["checked"]) == {
        "concept_maps",
        "attribution_maps",
        "relevance_maps",
        "tau",
    }
    assert max(maps["max_abs"].values()) < 1e-5
    with pytest.raises(ValueError, match="base"):
        save_fit(extension, tmp_path / "bad", scope=study["scope"])
    results = run_study(
        **study,
        recipes={"ice": {"k": 2}},
        output=tmp_path / "native",
        ice_presence="native",
    )
    assert results["ice"]["readouts"]["test"] == 3


def test_invalid_scope_and_split(study, tmp_path):
    model = study["model"]
    m = PCABaseline.fit(model, study["train"].values(), k=2)
    path = tmp_path / "pca.pt"
    save_fit(m, path, scope=study["scope"])
    with pytest.raises(ValueError, match="mismatch"):
        load_fit(PCABaseline, path, model, scope=Scope("model", "features", "0"))
    with pytest.raises(ValueError, match="expected"):
        load_fit(ICE, path, model, scope=study["scope"])
    with pytest.raises(ValueError, match="differs"):
        measure(m, study["test"].items(), predict=lambda x: m.predict(x) + 1)
    with pytest.raises(ValueError, match="disjoint"):
        run_study(
            **(study | dict(test=study["train"])),
            recipes={"pca": {"k": 2}},
            output=tmp_path,
        )


def test_variable_prefixes(tmp_path):
    with torch.random.fork_rng():
        torch.manual_seed(33)
        head = nn.Linear(4, 8)
        inputs = [torch.randn(n, 4) for n in (1, 3, 7, 5)]
    model = token_model(lambda x: x, head, target=2)
    scope = Scope("text", "final", "2")
    m = ResidualSAE.fit(model, inputs[:3], k=5, steps=4)
    save_fit(m, tmp_path / "sae.pt", scope=scope)
    replay = load_fit(ResidualSAE, tmp_path / "sae.pt", model, scope=scope)
    assert evaluate(replay, inputs) == evaluate(m, inputs)
    assert replay.native_maps(inputs[-1]).shape == (5, 5)
    result, _ = measure(
        replay, [("prefix", inputs[-1])], predict=lambda x: head(x[-1])[2]
    )
    assert set(result["rmse"]) == {"RE", "FE"}
