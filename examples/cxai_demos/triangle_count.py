"""Kandinsky counting with an irrelevant, correlated diamond color."""

from dataclasses import dataclass
from itertools import product

import torch
from threadpoolctl import threadpool_limits
from torch import nn

from cxai import decompose
from cxai.components import Layer, magnitude, spatial_mean
from cxai.components.fitting import fit_subspaces
from cxai.extensions.recipes import (
    CellContributions,
    FromLocalization,
    PixelRelevance,
    RelevanceFromAttribution,
)
from cxai.extensions.post_hoc import extend_spatial_dictionary
from cxai.methods import ICE, MCD
from cxai_demos.count_crp import counting_crp
from cxai_demos.kandinsky import SHAPES, SIDE
from cxai_demos.shape_concepts import REGION_METHODS, fit_regions

COLORS = ("red", "blue", "green")
CUES = ("purple", "orange")
TARGET = "At least two triangles"


@dataclass(frozen=True)
class CountScenes:
    images: torch.Tensor
    shapes: torch.Tensor
    orange: torch.Tensor
    masks: torch.Tensor

    @property
    def counts(self):
        return (self.shapes == SHAPES.index("triangle")).sum(1)

    @property
    def labels(self):
        return self.counts >= 2

    def objects(self, i):
        return [
            f"{c} {SHAPES[s]}" for c, s in zip(COLORS, self.shapes[i], strict=True)
        ] + [CUES[int(self.orange[i])] + " diamond"]


def scenes(n, seed, *, training=False):
    """Sample balanced layouts. Outside training each layout occurs in both colors."""
    if n <= 0 or n % 8:
        raise ValueError("use a positive multiple of eight layouts")
    rng = torch.Generator().manual_seed(seed)

    def draw(low, high, *shape):
        return torch.randint(low, high, shape, generator=rng)

    # Balance the decision, with more examples near the count boundary.
    count = torch.tensor([0, 1, 1, 1, 2, 2, 2, 3]).repeat(n // 8)
    order = torch.rand(n, 3, generator=rng).argsort(1)
    shapes = torch.where(order < count[:, None], 0, draw(1, 3, n, 3))
    centers = torch.tensor(list(product((12, 36), repeat=2)))
    pos = centers[torch.rand(n, 4, generator=rng).argsort(1)]
    pos += draw(-2, 3, n, 4, 2)
    radius = draw(6, 10, n, 4, 1, 1)
    y, x = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
    dy = y - pos[:, :, 0, None, None]
    dx = x - pos[:, :, 1, None, None]
    shape = torch.cat((shapes, torch.full((n, 1), 3)), 1)[:, :, None, None]
    masks = torch.where(
        shape == 0,
        (dy <= radius) & (2 * dx.abs() <= dy + radius),
        torch.where(
            shape == 1,
            torch.maximum(dx.abs(), dy.abs()) <= radius - 1,
            torch.where(
                shape == 2,
                dx.square() + dy.square() <= (radius - 1).square(),
                dx.abs() + dy.abs() <= radius,
            ),
        ),
    )
    if training:
        orange = count >= 2
        flip = torch.randperm(n, generator=rng)[: n // 40]
        orange[flip] = ~orange[flip]
    else:
        orange = torch.tensor([False, True]).repeat(n)
        masks = masks.repeat_interleave(2, 0)
        shapes = shapes.repeat_interleave(2, 0)
    colors = torch.tensor(
        [
            [0.90, 0.10, 0.12],
            [0.06, 0.28, 0.92],
            [0.05, 0.65, 0.36],
            [0.55, 0.13, 0.86],
            [1.0, 0.55, 0.02],
        ]
    )
    pixels = colors[:4].expand(len(masks), -1, -1).clone()
    pixels[orange, 3] = colors[4]
    images = 1 - torch.einsum("nohw,noc->nchw", masks.float(), 1 - pixels)
    return CountScenes(images, shapes, orange, masks)


def network():
    layers = []
    channels = 3
    for width in (10, 16, 24):
        layers.extend(
            [
                nn.Conv2d(channels, width, 3, padding=1),
                nn.BatchNorm2d(width),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
        )
        channels = width
    return nn.Sequential(
        nn.Sequential(*layers),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(channels, 4),
    )


def train(data, *, seed=42, epochs=16):
    with torch.random.fork_rng(), threadpool_limits(2):
        torch.manual_seed(seed)
        net = network()
        opt = torch.optim.Adam(net.parameters(), lr=0.005)
        # The first logit answers the task. Auxiliary logits encourage the CNN
        # to retain triangle detectors for the red, blue and green objects.
        labels = torch.cat([data.labels[:, None], data.shapes == 0], 1).float()
        weights = torch.tensor([2.0, 1.0, 1.0, 1.0])
        for _ in range(epochs):
            for ix in torch.randperm(len(labels)).split(64):
                opt.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(data.images[ix]), labels[ix], weight=weights
                )
                loss.backward()
                opt.step()
        return net.eval()


def model(net):
    return decompose(net[0], classifier=net[-1], target=0)


def fit():
    """Use one counting logit. Only the four fitted methods need reference images."""
    data = scenes(640, 51, training=True)
    net = train(data)
    cut = model(net)
    reference = data.images[data.labels][:64]
    ice = ICE.fit(cut, reference, k=3, seed=42, max_iter=1500)
    with torch.no_grad():
        cells = net[0](reference).movedim(1, -1).flatten(0, 2)
    spaces = fit_subspaces([cells.unique(dim=0)], k=3, rank=2, seed=42, max_cells=448)
    mcd = MCD(Layer(cut.h), cut.g, spaces)
    size = SIDE, SIDE
    methods = {
        "ice": (
            ice,
            ice.extend(
                FromLocalization(spatial_mean, size=size),
                RelevanceFromAttribution(magnitude),
                CellContributions(),
                PixelRelevance(),
            ),
        ),
        "mcd": (mcd, extend_spatial_dictionary(mcd, kind="mcd", size=size)),
    }
    for name in REGION_METHODS:
        methods[name] = fit_regions([cut], reference, name, seed=42)[0]
    methods["crp"] = counting_crp(cut)
    return net, methods


def outcomes(logits, recovered, labels):
    """Rows indicate CNN correctness. Columns indicate agreement with the CNN."""
    correct = (logits > 0) == labels
    agree = (logits > 0) == (recovered > 0)
    return {
        "rightSame": correct & agree,
        "rightFlip": correct & ~agree,
        "wrongSame": ~correct & agree,
        "wrongFlip": ~correct & ~agree,
    }


def highlights(logits, recovered, labels):
    """Select illustrative examples, keeping each paired color intervention."""
    error = (logits - recovered).abs()
    margin = torch.minimum(logits.abs(), recovered.abs())
    choices = {}
    for key, mask in outcomes(logits, recovered, labels).items():
        if not mask.any():
            continue
        # Prefer close score recovery for agreements and clear margins for reversals.
        quality = margin if key.endswith("Flip") else -error
        if key.endswith("Same") and (mask & (margin > 0.25)).any():
            mask = mask & (margin > 0.25)
        choices[key] = int(quality.masked_fill(~mask, -torch.inf).argmax())
    return choices
