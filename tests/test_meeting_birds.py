"""Check the natural-image extension without downloading the CUB dataset."""

from pathlib import Path
import math

import pytest
import torch


def test_localization_conserves_signed_terms_and_bounded_relevance(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from meeting_birds import localize
    from meeting_agent import meeting_run

    # A low response with a negative weight supports the target. An exact
    # cancellation has no relevance, despite two nonzero spatial contributions.
    cells = torch.tensor([[[-2.0, 2.0, 1.0, 0.0, 1.0], [-4.0, 1.0, -1.0, 0.0, 1.0]]])
    weights = torch.tensor([-1.0, -1.0, 1.0, 0.0, 1.0])
    z = cells.mean((0, 1))
    terms = z * weights
    signed, relevance, maps = localize(cells, weights, terms)
    assert signed[..., 2].abs().sum() > 0 and maps[..., 2].sum() == 0
    assert maps.isfinite().all() and maps.min() >= 0 and maps.max() <= 1
    assert relevance[0].item() == pytest.approx(1 - math.exp(-3))
    assert signed.sum((0, 1)).tolist() == [3, -1.5, 0, 0, 1]
    row = dict(
        c=z.sigmoid().tolist(),
        r=relevance.tolist(),
        phi=terms.tolist(),
        relevance_maps=maps.movedim(-1, 0).tolist(),
        bias=0.25,
        score=2.75,
        f_A=2.75,
        recovered=2.75,
    )
    data = {
        "birds": {
            "names": ["wing", "beak", "body", "back", "tail"],
            "images": {"1": row},
        }
    }
    trace = meeting_run(data, ("birds", "resnet18", "lf-cbm", "1"))["trace"]
    assert trace["selected"] == [0, 1, 4]
    prose = trace["writer"]["text"]
    assert "below-average" in prose and "raises the score by 3" in prose
    assert prose.index("wing") < prose.index("tail") < prose.index("beak")
    assert trace["reporter"]["original"] == trace["reporter"]["recovered"]


def test_localization_rejects_incompatible_attributions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from meeting_birds import localize

    with pytest.raises(AssertionError):
        localize(torch.ones(7, 7, 2), torch.ones(2), torch.zeros(2))
