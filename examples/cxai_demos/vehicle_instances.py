"""Worked vehicle realizations shared by the notebooks and demos."""

import torch

from cxai import Realization
from cxai.components import NMF, AffineProbes, Layer, Suffix, magnitude, spatial_max
from cxai.components.spatial import RegionReplacement
from cxai.extensions.ante_hoc import extend_mean_head
from cxai.extensions.recipes import (
    CellContributions,
    FromLocalization,
    PixelRelevance,
    RelevanceFromAttribution,
)
from cxai.extensions.tcav import extend_tcav
from cxai.methods.cbm_logits import CBMLogits
from cxai.methods.crp import CRP
from cxai.methods.ice import ICE
from cxai.methods.tcav import TCAV
from cxai_demos.datasets import vehicles
from cxai_demos.models import vehicles as vehicle_model


def vehicle_cbm(y: int) -> CBMLogits:
    model = vehicle_model.concept_logit_model(y)
    return CBMLogits(model.h, model.g)


def extend_vehicle_cbm(method: CBMLogits) -> CBMLogits:
    # The cell logits average to 2 * occupied parent cells - 1.
    def cell_logits(x):
        return 18 * vehicle_model.spatial_parts(x) - 1

    # Display sigmoid(2 * part - 1) so that even concentrated evidence
    # remains invertible. The readout restores the scale and offset.
    return extend_mean_head(
        method, cell_logits, grid=None, logit_scale=9, logit_offset=8
    )


def vehicle_tcav(y: int) -> TCAV:
    model = vehicle_model.pooled_part_model(y)
    # The first three part coordinates stand in for fitted, oriented separators.
    normals = torch.eye(4, dtype=vehicles.DTYPE)[:3]
    return TCAV(
        Layer(model.h), Suffix(model.g), AffineProbes(normals, normals.new_zeros(3))
    )


def vehicle_regions() -> RegionReplacement:
    height, width = vehicles.IMAGE_SIZE
    blank = torch.zeros((height, width, 3), dtype=vehicles.DTYPE)
    rows, cols = vehicle_model.spatial_parts(blank).shape[:2]
    region = (torch.arange(height) * rows // height)[:, None] * cols
    region = region + torch.arange(width) * cols // width
    return RegionReplacement(region, blank, include_insertion=True)


def extend_vehicle_tcav(method: TCAV) -> TCAV:
    x = vehicles.dataset()["x2"]
    blank = torch.zeros_like(x)
    calibration = [method.latent(blank)]
    for color in vehicles.COLORS[:3]:  # isolate wheels, pedals and helmet
        pixels = (x == x.new_tensor(color) / 255).all(-1)
        calibration.append(method.latent(torch.where(pixels[..., None], x, blank)))

    # The decoded head is affine, so one midpoint gives the exact integral.
    return extend_tcav(
        method,
        calibration_states=torch.stack(calibration),
        replacement=vehicle_regions(),
        steps=1,
    )


def vehicle_ice(y: int, *, exact_rays: bool = False) -> ICE:
    model = vehicle_model.spatial_model(y)
    fitting_image = vehicles.dataset()["x2"]
    features = model.h(fitting_image)
    scales = features.amax(dim=-1)
    occupied = scales > 0
    rays = features[occupied] / scales[occupied].unsqueeze(-1)
    dictionary, assignments = torch.unique(rays, dim=0, return_inverse=True)
    if len(dictionary) != 3:
        raise ValueError("The exact three-ray fit requires three observed directions.")

    # Identify the fitted rays by their spatial support, in the display order.
    parts = vehicle_model.spatial_parts(fitting_image)[occupied]
    order = assignments[parts[:, :3].argmax(dim=0)]
    if order.unique().numel() != 3:
        raise ValueError(
            "Expected distinct fitted directions for wheels, pedals and helmet."
        )
    return ICE(
        Layer(model.h),
        model.g,
        dictionary=NMF(dictionary[order], exact_rays=exact_rays),
    )


def extend_vehicle_ice(method: ICE, *, alpha=spatial_max) -> Realization:
    return method.extend(
        FromLocalization(alpha, size=vehicles.IMAGE_SIZE),
        RelevanceFromAttribution(magnitude),
        CellContributions(),
        PixelRelevance(),
    )


def vehicle_crp(y: int) -> CRP:
    model = vehicle_model.spatial_model(y)

    def to_layer(z):
        # The selected logit is a weighted mean over the spatial cells.
        return z * model.g.weight / (z.shape[0] * z.shape[1])

    return CRP(
        model.h,
        model.g,
        channels=len(vehicle_model.CHANNEL_NAMES),
        to_layer=to_layer,
        to_input=vehicle_model.propagate_to_rgb,
    )
