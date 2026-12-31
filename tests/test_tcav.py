import pytest
import torch
from cxai_demos.components import inventory
from cxai_demos.datasets.vehicles import COLORS, dataset
from cxai_demos.report import explain
from cxai_demos.vehicle_instances import (
    extend_vehicle_tcav,
    vehicle_regions,
    vehicle_tcav,
)

from cxai.components import AffineProbes, Layer, Suffix
from cxai.components.spatial import RegionReplacement
from cxai.components.vector import IntegratedGradients, ProbeReconstruction
from cxai.methods.tcav import TCAV


def test_tcav_uses_oriented_unit_normals_and_original_target():
    model = TCAV(
        Layer(lambda x: x),
        Suffix(lambda z: z[0] ** 2 - z[1]),
        AffineProbes(
            torch.tensor([[2.0, 0.0], [0.0, -3.0]]), torch.tensor([-2.0, 3.0])
        ),
    )
    x = torch.tensor([1.0, 2.0])
    row = explain(model, x)
    torch.testing.assert_close(row["C"], torch.tensor([0.0, -1.0]))
    torch.testing.assert_close(row["c"], torch.zeros(2))
    torch.testing.assert_close(model.sensitivities(x), torch.tensor([2.0, 1.0]))
    torch.testing.assert_close(row["r"], torch.ones(2))
    torch.testing.assert_close(model.cohort_score([x, -x]), torch.tensor([0.5, 1.0]))
    assert set(row) == {"z", "f", "C", "c", "r", "native_relevance"}
    torch.testing.assert_close(row["native_relevance"], model.sensitivities(x))
    assert inventory(model)["sigma"].operation is model.sigma
    with pytest.raises(ValueError, match="nonempty"):
        model.cohort_score([])


@pytest.mark.parametrize("y", [0, 1])
def test_extended_tcav_targets_maps_and_original(y):
    model = vehicle_tcav(y)
    original = model
    published = inventory(original)
    model = extend_vehicle_tcav(model)
    for name, image in dataset().items():
        row = explain(model, image)
        torch.testing.assert_close(row["r"], model.r(image))
        torch.testing.assert_close(row["r_dec"], model.tau(row["phi"]))
        torch.testing.assert_close(model.alpha(row["concept_maps"]), row["c"])
        torch.testing.assert_close(
            model.alpha_attr(row["attribution_maps"]), row["phi"]
        )
        torch.testing.assert_close(model.alpha_rel(row["relevance_maps"]), row["r_dec"])
        reference_score = model.g(model.D(torch.zeros_like(row["C"])))
        torch.testing.assert_close(row["phi"].sum() + reference_score, row["f_A"])
        if y == 1 and name == "x1":
            assert (
                row["r"][2] == 1
                and row["r_dec"][2] == row["phi"][2] == row["c"][2] == 0
            )
        if y == 0 and name == "x3":
            assert row["f"].item() == 5 and row["f_A"].item() == pytest.approx(3)
    assert inventory(original) == published
    assert "r_dec" not in explain(original, image)
    assert "r_dec" in explain(model, image)


def test_tcav_helmet_localizes_to_the_four_tiles_containing_helmet_pixels():
    x = dataset()["x2"]
    partition = vehicle_regions().regions
    assert partition.unique().numel() == 81
    helmet = (x == x.new_tensor(COLORS[2]) / 255).all(-1)
    occupied = partition[helmet].unique()
    assert len(occupied) == 4
    expected = torch.isin(partition, occupied)
    method = vehicle_tcav(1)
    method = extend_vehicle_tcav(method)
    row = explain(method, x)
    for key in ("concept_maps", "attribution_maps", "relevance_maps"):
        torch.testing.assert_close(row[key][..., 2] > 0, expected)
    torch.testing.assert_close(row["attribution_maps"][..., 2].sum(), x.new_tensor(3.0))


def test_decoding_integration_and_replacement_conditions():
    # A rank-deficient calibration sample has a unique minimum-norm solution.
    states = torch.tensor([[2.0, 0.0], [2.0, 2.0]], dtype=torch.float64)
    decoder = ProbeReconstruction.fit(lambda z: z[:1] * 0, states)
    torch.testing.assert_close(
        decoder.coefficients, states.new_tensor([[0.0, 0.0], [2.0, 1.0]])
    )
    w = states.new_tensor([2.0, -3.0])
    phi = IntegratedGradients(lambda z: z[0] ** 2 + z[1])
    torch.testing.assert_close(phi(w), w.new_tensor([4.0, -3.0]))
    partition = torch.tensor([[0, 0], [1, 0]])
    image = torch.ones(2, 2, 1)
    rule = RegionReplacement(partition, torch.zeros_like(image))
    field = rule(
        image, lambda x: x.sum().reshape(1), torch.tensor([-2.0]), absolute=True
    )
    torch.testing.assert_close(field, torch.full_like(field, -0.5))
    with pytest.raises(ValueError, match="no region replacement response"):
        rule(image, lambda _: torch.ones(1), torch.ones(1), absolute=False)
