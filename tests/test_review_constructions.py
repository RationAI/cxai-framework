"""Numerical checks independent of the manuscript's catalogue abbreviations."""

import pytest
import torch
from cxai_demos.index import VARIANTS
from cxai_demos.report import explain

from cxai.components.detectors import RuleGate
from cxai.components.dictionaries import (
    SimilarityDictionary,
    Subspaces,
    largest_indices,
    predictive_dictionary_loss,
)
from cxai.components.rules import (
    grouped_shapley,
    max_allocation,
    region_shapley,
    relative,
    shapley,
)
from cxai.components.spatial import RegionReplacement

cases = {c.id: c for c in VARIANTS}


def test_direct_sum_is_oblique_and_recovers_input():
    b = torch.tensor([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    subspaces = Subspaces([b[:, 0:1], b[:, 1:2]])
    z = b.new_tensor([0.0, 1.0, 0.75])
    w = subspaces.encode(z)
    torch.testing.assert_close(w[:, 0], b.new_tensor([-1.0, 0.0, 0.0]))
    torch.testing.assert_close(w[:, 1], b.new_tensor([1.0, 1.0, 0.0]))
    torch.testing.assert_close(w.sum(-1), z)


def test_dictionary_normalization_and_thresholds():
    directions = torch.eye(2)
    d = SimilarityDictionary(directions, 0.3, lambda w: w)
    torch.testing.assert_close(
        d.encode(torch.tensor([3.0, 4.0])), torch.tensor([0.6, 0.8])
    )
    torch.testing.assert_close(d.encode(torch.tensor([-1.0, 0.0])), torch.zeros(2))
    assert largest_indices(torch.ones(4), 2).tolist() == [0, 1]


def test_face_preserves_both_predictions_across_pooling():
    case = cases["face"]
    x = case.sample()
    m = case.make()
    old = explain(m, x)
    base = m
    m = case.extend(base)
    new = explain(m, x)
    for name in ("f", "f_A"):
        torch.testing.assert_close(new[name], old[name])
    torch.testing.assert_close(new["C"].mean((0, 1)), old["C"])
    w = new["C"].detach().requires_grad_()
    probability = m.g(m.D(w))[0]
    gradients = torch.autograd.grad(probability, w)[0]
    torch.testing.assert_close(new["phi"], (w * gradients).sum((0, 1)))
    m = base
    torch.testing.assert_close(m.representations(x), old["C"])


def test_face_fit_penalty_has_forward_kl_orientation():
    x = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    atoms = torch.eye(2, dtype=x.dtype)
    w = torch.tensor([[2.0, 0.5]], dtype=x.dtype)
    p, q = x.softmax(-1), w.softmax(-1)
    expected = 0.5 * (x - w).square().sum() + 2 * (p * (p.log() - q.log())).sum()
    torch.testing.assert_close(
        predictive_dictionary_loss(x, w, atoms, lambda v: v.softmax(-1), 2), expected
    )


def test_dcr_truth_and_gate_are_distinct():
    w = torch.tensor([[0.0, 0.0], [0.2, 0.7]])
    g = RuleGate(lambda w: w.new_tensor([0.8, 0.4]), lambda w: w.new_tensor([1.0, 0.0]))
    torch.testing.assert_close(g.literals(w), torch.tensor([0.2, 1.0]))
    case = cases["dcr"]
    m = case.make()
    m = case.extend(m)
    row = explain(m, case.sample())
    torch.testing.assert_close(row["phi"].min(), row["f"])
    torch.testing.assert_close(row["original_relevance"], m.rule(row["C"]))
    torch.testing.assert_close(
        row["r"], (row["phi"] == row["f"]).to(w.dtype).to(row["r"])
    )
    torch.testing.assert_close(
        m.tau(torch.tensor([0.6, 0.6, 0.7])), torch.tensor([1.0, 1.0, 0.0])
    )


def test_coalitions_respect_nested_efficiency():
    w = torch.tensor([[1.0, 2.0], [3.0, -4.0]], dtype=torch.float64)
    ref = torch.ones_like(w) * 0.1

    def score(v):
        return v[0, 0] * v[1, 1] + v[1, 0] * v[0, 1] + v.sum()

    terms = shapley(score, w, ref)
    torch.testing.assert_close(terms.sum(), score(w) - score(ref))
    torch.testing.assert_close(grouped_shapley(score, w, ref).sum(0), terms)
    regions = torch.tensor([[0, 0], [1, 1]])
    field = region_shapley(score, w, ref, regions)
    torch.testing.assert_close(field.sum(), score(w) - score(ref))
    torch.testing.assert_close(relative(torch.zeros(2)), torch.zeros(2))


def test_tied_maxima_and_inadmissible_replacement():
    w = torch.tensor([[[2.0], [1.0]], [[0.0], [2.0]]])
    torch.testing.assert_close(
        max_allocation(w, torch.tensor([-4.0])),
        torch.tensor([[[-2.0], [0.0]], [[0.0], [-2.0]]]),
    )
    ref = torch.zeros(1, 2, 1)
    replacement = RegionReplacement(torch.tensor([[0, 1]]), ref)
    with pytest.raises(ValueError, match="no region replacement response"):
        replacement(ref, lambda x: x.sum().reshape(1), torch.ones(1), absolute=False)


@pytest.mark.parametrize("case", VARIANTS, ids=lambda c: c.id)
def test_extensions_leave_published_realization_unchanged(case):
    m, x = case.make(), case.sample()
    before = explain(m, x)
    base = m
    m = case.extend(base)
    new = explain(m, x)
    for key in ("c", "r", "r_dec", "relevance_maps"):
        if key in new:
            assert ((new[key] >= -1e-10) & (new[key] <= 1 + 1e-10)).all(), key
    m = base
    after = explain(m, x)
    assert before.keys() == after.keys()
    for key in before:
        torch.testing.assert_close(after[key], before[key])


def test_prototree_integrates_from_neutral_routing():
    case = cases["prototree"]
    method = case.make()
    method = case.extend(method)
    row = explain(method, case.sample())
    neutral = torch.full_like(row["C"], 0.5)
    torch.testing.assert_close(row["phi"].sum(), row["f"] - method.g(neutral))


def test_car_detector_map_explains_density():
    case = cases["car"]
    method, x = case.make(), case.sample()
    reference = torch.zeros_like(x)
    change = method.density(method.h(x), 0) - method.density(method.h(reference), 0)
    assert abs(change) > 0.01
    torch.testing.assert_close(
        method.detector_map(x, 0, reference).sum(), change, rtol=1e-4, atol=1e-7
    )


def test_classifsae_reference_matches_surrounding_context():
    case = cases["classifsae"]
    method, x = case.make(), case.sample()
    base = method
    method = case.extend(base)
    row = explain(method, x)
    assert row["reconstructed"][1].shape == row["z"][1].shape
    with pytest.raises(ValueError, match="sequence of length"):
        explain(method, x[:-1])
    method = base
    assert method.predict(x[:-1]).ndim == 0


def test_variable_group_widths_decode_without_padding_artifacts():
    from cxai.components.dictionaries import GroupDictionary

    basis = torch.eye(3)
    groups = (basis[:1], basis[1:])
    bank = GroupDictionary.from_groups(
        groups, groups, [torch.zeros(1), torch.zeros(2)], torch.zeros(3), 2
    )
    x = torch.tensor([2.0, -3.0, 1.0])
    w = bank.encode(x)
    assert w[1, 0] == 0
    torch.testing.assert_close(bank.decode(w), x)


def test_senn_can_report_scores_when_region_localization_is_undefined():
    from cxai_demos.datasets import vehicles

    from cxai.components.localization import UndefinedLocalization

    case = cases["senn"]
    method = case.make()
    method = case.extend(method)
    x = vehicles.dataset()["x1"]
    with pytest.raises(UndefinedLocalization):
        explain(method, x)
    row = explain(method, x, allow_undefined_maps=True)
    assert set(row.undefined_maps) == {"concept_maps"}
    torch.testing.assert_close(row["phi"].sum(), row["f"])
    assert "attribution_maps" in row and "relevance_maps" in row


def test_review_prototypes_score_each_fine_vehicle_patch():
    from cxai_demos.image_review import DIRECTIONS
    from cxai_demos.models.vehicles import spatial_parts

    case = cases["protopnet"].for_image_class("Motorcycle")
    x = case.sample()
    method = case.make()
    row = explain(method, x)
    parts = spatial_parts(x)[..., :3]
    assert parts.shape == row["z"].shape == (9, 9, 3)
    distance = (parts[..., None, :] - DIRECTIONS).square().sum(-1)
    torch.testing.assert_close(row["z"], ((1 + distance) / (0.01 + distance)).log())
    # Neighboring patches within a single former parent cell carry different helmet evidence.
    assert parts[1, 3, 2] != parts[1, 4, 2]
    assert row["z"][1, 3, 2] != row["z"][1, 4, 2]
