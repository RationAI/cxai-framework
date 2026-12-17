"""Four RGB vehicle inputs with identifiable parts."""

from typing import Annotated, TypeAlias

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import Tensor


X: TypeAlias = Annotated[Tensor, "RGB image with floating-point pixels in [0, 1]"]


IMAGE_SIZE = (72, 72)
CLASSES = ("Bicycle", "Motorcycle")
CONCEPTS = ("Wheels", "Pedals", "Helmet")
COLORS = ((79, 63, 107), (21, 139, 88), (236, 146, 41), (160, 102, 51))
DTYPE = torch.float64


def vehicle_image(*, motorcycle=False, helmet=False, basket=False) -> Tensor:
    image = Image.new("RGB", IMAGE_SIZE, "#e8f4fa")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 64, 71, 71), fill="#aebfba")
    ink, mint = "#2e3a49", "#3a9d98"
    for cx in (12, 60):
        draw.ellipse(
            (cx - 9, 51, cx + 9, 69), fill="#ffffff", outline=COLORS[0], width=3
        )
        draw.line((cx - 5, 56, cx + 5, 64), fill="#9ba7ae")
        draw.line((cx - 5, 64, cx + 5, 56), fill="#9ba7ae")
    draw.line([(12, 60), (26, 41), (36, 59), (12, 60)], fill=mint, width=3)
    draw.line([(26, 41), (51, 39), (36, 59)], fill=mint, width=3)
    draw.line([(60, 60), (50, 36), (54, 33)], fill=ink, width=2)
    draw.line([(21, 39), (29, 39)], fill=ink, width=3)
    if motorcycle:
        draw.polygon(
            [(11, 44), (23, 39), (35, 40), (44, 35), (51, 39), (44, 50), (20, 51)],
            fill="#df785a",
            outline=ink,
        )
    if basket:
        draw.polygon(
            [(4, 29), (21, 29), (19, 40), (7, 40)], fill=COLORS[3], outline=ink
        )
        for cx in (9, 13, 17):
            draw.line((cx, 31, cx, 38), fill="#ebcf96")
    draw.line([(25, 38), (33, 49), (34, 57)], fill=ink, width=4)
    draw.line((25, 37, 33, 23), fill="#24615d", width=6)
    draw.line([(32, 25), (40, 34), (50, 35)], fill="#b77354", width=3)
    draw.ellipse((30, 10, 40, 22), fill="#e6b28f", outline=ink)
    if helmet:
        draw.pieslice((28, 6, 42, 18), 180, 360, fill=COLORS[2], outline=ink)
    if not motorcycle:
        draw.line([(32, 62), (35, 62), (39, 55), (42, 55)], fill=COLORS[1], width=2)
    return torch.from_numpy(np.array(image)).to(DTYPE) / 255


# The drawing specification also supplies labels independently of any predictor.
DRAWINGS = {
    "x1": {},
    "x2": {"helmet": True},
    "x3": {"helmet": True, "basket": True},
    "x4": {"motorcycle": True, "helmet": True},
}


def dataset() -> dict[str, X]:
    """Four named example inputs. Each call returns fresh image tensors."""
    return {key: vehicle_image(**options) for key, options in DRAWINGS.items()}
