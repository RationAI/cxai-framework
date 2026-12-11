"""Generated from worked_instances.ipynb by scripts/build_docs.py."""
# ruff: noqa: E402

import torch
from cxai.datasets import vehicles
from cxai.models import vehicles as vehicle_model


from cxai.extensions.ante_hoc import extend_mean_head
from cxai.variants.cbm import CBMLogits


def vehicle_cbm(y: int) -> CBMLogits:
    model = vehicle_model.concept_logit_model(y)
    return CBMLogits(model.h, model.g)


def extend_vehicle_cbm(method: CBMLogits) -> None:
    # The cell logits average to 2 * occupied parent cells - 1.
    def cell_logits(x):
        return 18 * vehicle_model.spatial_parts(x) - 1

    # Display sigmoid(2 * part - 1) so that even concentrated evidence
    # remains invertible. The readout restores the scale and offset.
    extend_mean_head(method, cell_logits, grid=None, logit_scale=9, logit_offset=8)


from cxai.variants.tcav import TCAV


def vehicle_tcav(y: int) -> TCAV:
    model = vehicle_model.pooled_part_model(y)
    # The first three part coordinates stand in for fitted, oriented separators.
    normals = torch.eye(4, dtype=vehicles.DTYPE)[:3]
    return TCAV(model.h, model.g, normals=normals, intercepts=normals.new_zeros(3))


from cxai.catalogue.spatial import RegionReplacement
from cxai.extensions.tcav import extend_tcav


def vehicle_regions() -> RegionReplacement:
    height, width = vehicles.IMAGE_SIZE
    blank = torch.zeros((height, width, 3), dtype=vehicles.DTYPE)
    rows, cols = vehicle_model.spatial_parts(blank).shape[:2]
    region = (torch.arange(height) * rows // height)[:, None] * cols
    region = region + torch.arange(width) * cols // width
    return RegionReplacement(region, blank, include_insertion=True)


def extend_vehicle_tcav(method: TCAV) -> None:
    x = vehicles.dataset()["x2"]
    blank = torch.zeros_like(x)
    calibration = [method.latent(blank)]
    for color in vehicles.COLORS[:3]:  # isolate wheels, pedals and helmet
        pixels = (x == x.new_tensor(color) / 255).all(-1)
        calibration.append(method.latent(torch.where(pixels[..., None], x, blank)))

    # The decoded head is affine, so one midpoint gives the exact integral.
    extend_tcav(method, calibration_states=torch.stack(calibration),
                replacement=vehicle_regions(), steps=1)


from cxai.variants.ice import ICE


def vehicle_ice(y: int) -> ICE:
    model = vehicle_model.spatial_model(y)
    dictionary = torch.tensor([[1, 1, 0, 0],   # wheels
                               [0, 1, 0, 0],   # pedals
                               [0, 1, 1, 0]],  # helmet
                              dtype=vehicles.DTYPE)
    return ICE(model.h, model.g, dictionary=dictionary)


from cxai.catalogue.spatial import spatial_max
from cxai.extensions.ice import extend_ice


def extend_vehicle_ice(method: ICE, *, alpha=spatial_max, enabled=True) -> None:
    extend_ice(method, size=vehicles.IMAGE_SIZE, alpha=alpha, enabled=enabled)


from cxai.variants.crp import CRP


def vehicle_crp(y: int) -> CRP:
    model = vehicle_model.spatial_model(y)

    def to_layer(z):
        # The selected logit is a weighted mean over the spatial cells.
        return z * model.g.weight / (z.shape[0] * z.shape[1])

    return CRP(model.h, model.g, channels=len(vehicle_model.CHANNEL_NAMES),
               to_layer=to_layer, to_input=vehicle_model.propagate_to_rgb)
