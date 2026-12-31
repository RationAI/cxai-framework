import pytest
import torch
from cxai_demos.datasets.vehicles import COLORS, dataset
from cxai_demos.models.vehicles import propagate_to_rgb
from cxai_demos.report import explain
from cxai_demos.vehicle_instances import (
    extend_vehicle_ice,
    vehicle_cbm,
    vehicle_crp,
    vehicle_ice,
    vehicle_tcav,
)


@pytest.mark.parametrize("y", [0, 1])
def test_one_predictor_at_four_decompositions(y):
    images = list(dataset().values())
    # Several occurrences outside the four fixtures; the appendix example’s max encoding would differ.
    extra = torch.zeros(9, 15, 3, dtype=torch.float64)
    for i, color in enumerate(COLORS):
        extra[i, :, :] = extra.new_tensor(color) / 255
    inputs = [*images, extra, torch.zeros_like(extra)]
    ice, cbm, tcav, crp = (
        vehicle_ice(y),
        vehicle_cbm(y),
        vehicle_tcav(y),
        vehicle_crp(y),
    )
    for x in inputs:
        original = ice.predict(x)
        row = explain(cbm, x)
        torch.testing.assert_close(row["c"], row["C"].sigmoid())
        torch.testing.assert_close(row["f_A"], original)
        torch.testing.assert_close(tcav.predict(x), original)
        conditioned = explain(crp, x)
        torch.testing.assert_close(conditioned["f_A"], original)
        torch.testing.assert_close(conditioned["phi"].sum(), original)
        torch.testing.assert_close(
            crp.alpha_attr(conditioned["attribution_maps"]), conditioned["phi"]
        )
        assert conditioned["attribution_maps"].shape == (*x.shape[:2], 4)
    if y == 0:
        x = images[2]
        basket = (x == x.new_tensor(COLORS[3]) / 255).all(-1)
        field = crp.attribution_localization(x)[..., 3]
        assert field[basket].sum().item() == pytest.approx(2)
        assert field[~basket].count_nonzero() == 0
        assert ice.induced_predict(x).item() == pytest.approx(3)


def test_mixed_channel_propagation_through_pooling_ties():
    x = torch.zeros(6, 6, 3, dtype=torch.float64)
    for pos, part in [((0, 0), 0), ((0, 1), 0), ((1, 0), 1)]:
        x[pos] = x.new_tensor(COLORS[part]) / 255
    seed = x.new_zeros(3, 3, 4)
    seed[0, 0, 1] = -5  # wheel:pedal mixing is 4.5:18, with two matching wheel pixels.
    pixels = propagate_to_rgb(x, seed).sum(-1)
    expected = torch.zeros_like(pixels)
    expected[0, :2] = -0.5
    expected[1, 0] = -4
    torch.testing.assert_close(pixels, expected)


def test_vehicle_ice_fit_and_unseen_basket():
    images = dataset()
    for target, scores in enumerate(((3.0, 5.0), (4.0, 4.0))):
        method = vehicle_ice(target)
        fitted = explain(method, images["x2"])
        basket = explain(method, images["x3"])
        torch.testing.assert_close(fitted["reconstructed"], fitted["z"])
        torch.testing.assert_close(basket["C"], fitted["C"])
        assert fitted["f"].item() == pytest.approx(scores[0])
        assert basket["f"].item() == pytest.approx(scores[1])
        assert basket["f_A"].item() == pytest.approx(scores[0])


def test_ice_helmet_on_shared_vehicle_grid():
    x = dataset()["x3"]
    pixels = (x == x.new_tensor(COLORS[2]) / 255).all(-1)
    occupied = pixels.reshape(9, 8, 9, 8).any(dim=(1, 3))
    assert occupied.sum().item() == 4
    for target, expected in enumerate((0.0, 3.0)):
        ice = vehicle_ice(target)
        ice = extend_vehicle_ice(ice)
        row = explain(ice, x)
        assert row["z"].shape == (9, 9, 4)
        torch.testing.assert_close(vehicle_crp(target).latent(x), row["z"])
        assert row["concept_maps"][..., 2].sum().item() == 67
        cells = row["attribution_maps"][..., 2].reshape(9, 8, 9, 8).sum(dim=(1, 3))
        assert cells.sum().item() == pytest.approx(expected)
        torch.testing.assert_close(cells.sum(), row["phi"][2])
        torch.testing.assert_close(cells > 0, occupied & (expected > 0))


def test_cbm_review_localizes_parts_on_the_fine_grid_and_recovers_presence():
    from cxai_demos.index import VARIANTS

    case = next(case for case in VARIANTS if case.id == "cbm-logits")
    for label in ("Bicycle", "Motorcycle"):
        configured = case.for_image_class(label)
        method = configured.make()
        method = configured.extend(method)
        for x in dataset().values():
            row = explain(method, x)
            cells = row["concept_maps"][::8, ::8]
            assert cells.shape == (9, 9, 4)
            assert ((cells > 0) & (cells < 1)).all()
            torch.testing.assert_close(
                cells.repeat_interleave(8, 0).repeat_interleave(8, 1),
                row["concept_maps"],
            )
            for i, color in enumerate(COLORS):
                pixels = (x == x.new_tensor(color) / 255).all(-1)
                occupied = pixels.reshape(9, 8, 9, 8).any(dim=(1, 3))
                torch.testing.assert_close(
                    cells[..., i] > cells.new_tensor(-1).sigmoid(), occupied
                )
                torch.testing.assert_close(
                    method.alpha(row["concept_maps"][..., i]), row["c"][i]
                )
            torch.testing.assert_close(
                method.alpha_attr(row["attribution_maps"]), row["phi"]
            )
