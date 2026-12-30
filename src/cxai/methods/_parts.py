"""Shared checks for fitting image dictionaries."""

import torch

from cxai.components.spatial import GAP


def image_fields(model, inputs):
    if not isinstance(model.g, GAP):
        raise ValueError("this image realization requires a pooled affine head")
    for x in inputs:
        with torch.no_grad():
            z = model.h(x)
        if z.ndim != 3 or z.shape[-1] != len(model.g.weight):
            raise ValueError("expected H × W × channels at the selected layer")
        yield z
