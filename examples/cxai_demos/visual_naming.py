"""Render localized evidence for a visual naming call."""

import base64
from io import BytesIO

import torch
from PIL import Image

from cxai.agents.exemplars import localized_crop


def image_data(tensor):
    pixels = (255 * tensor).round().to(torch.uint8).numpy()
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, "PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def _tile(view, side, *, pixelated):
    h, w = view.shape[:2]
    scale = (side - 6) / max(h, w)
    a, b = max(1, round(scale * h)), max(1, round(scale * w))
    tile = torch.ones((side, side, 3))
    top, left = (side - a) // 2, (side - b) // 2
    resized = torch.nn.functional.interpolate(
        view.float().permute(2, 0, 1)[None],
        size=(a, b),
        mode="nearest-exact" if pixelated else "bilinear",
        antialias=not pixelated,
    )
    tile[top : top + a, left : left + b] = resized[0].permute(1, 2, 0)
    return tile


def panel(images, examples, *, context=True):
    """Render a masked context view for parts, or detail alone for patterns."""
    views = [localized_crop(images[item.key], item) for item in examples]
    rgb = images[examples[0].key].detach().cpu()
    pixelated = max(rgb.shape[:2]) <= 96
    if not context:
        return image_data(
            torch.cat([_tile(v, 160, pixelated=pixelated) for v in views], 1)
        )

    weights = examples[0].weights.to(rgb)
    alpha = (weights / weights.max()).unsqueeze(-1)
    view = torch.lerp(0.35 + 0.65 * rgb.mean(-1, keepdim=True), rgb, alpha)
    active = alpha[..., 0] >= 0.5
    dilated = torch.nn.functional.max_pool2d(active[None].float(), 5, 1, 2)[0].bool()
    view[dilated & ~active] = view.new_tensor([0.85, 0, 0.52])
    views.insert(0, view)
    side = 144
    canvas = torch.ones((((len(views) + 1) // 2) * side, 2 * side, 3))
    for j, crop in enumerate(views):
        r, c = divmod(j, 2)
        canvas[r * side : (r + 1) * side, c * side : (c + 1) * side] = _tile(
            crop, side, pixelated=pixelated
        )
    return image_data(canvas)


def photo_observations(block, ask):
    """Describe each independent reference crop, keeping disagreements visible."""
    encoded = block["panel"].split(",", 1)[1]
    image = Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB")
    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    tiles = pixels.view(image.height, image.width, 3).chunk(
        len(block["references"]), dim=1
    )
    answers = [ask(image_data(tile.float() / 255)) for tile in tiles]
    label = " / ".join(dict.fromkeys(a.strip().strip(".") for a in answers))
    return label, answers


def shape_name(answer):
    """Shorten the vision model's color/shape phrasing without changing its guess."""
    if not answer:
        return None
    phrase = answer.strip().lower().replace("*", "").rstrip(".")
    phrase = phrase.removeprefix("the common foreground object in color is ")
    prefix = "the common foreground object in the image is a "
    if phrase.startswith(prefix):
        phrase = phrase.removeprefix(prefix).partition(". the color and shape")[0]
    for separator in (
        ". the shape is ",
        ". the shape in two words is ",
        ", and its shape is ",
        " and ",
        ", ",
    ):
        phrase = phrase.replace(separator, " ")
    return phrase


TILE_PROMPT = "Identify this single object. Give only the color and shape in two words."


def shape_consensus(answers):
    """Require a strict majority for each descriptor and for any combined label."""
    import re
    from collections import Counter

    def unique(text, pattern):
        tokens = set(re.findall(pattern, text.lower()))
        return tokens.pop() if len(tokens) == 1 else None

    def majority(items):
        return next(
            (k for k, n in Counter(items).items() if k and n > len(answers) / 2), None
        )

    if not answers:
        return None
    pairs = [
        (
            unique(a, r"\b(red|green|blue|orange|purple|yellow|pink|violet)\b"),
            unique(a, r"\b(triangle|square|circle|diamond|rectangle|rhombus)\b"),
        )
        for a in answers
    ]
    colors, shapes = zip(*pairs)
    color, shape = majority(colors), majority(shapes)
    if color and shape and pairs.count((color, shape)) > len(answers) / 2:
        return f"{color} {shape}"
    return shape or (f"{color} shapes" if color else "mixed shapes")
