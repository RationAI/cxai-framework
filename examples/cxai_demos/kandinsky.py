"""Small Kandinsky-style scenes for testing concept explanations on two binary tasks."""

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
from cxai_demos.shape_concepts import REGION_METHODS, fit_regions

SIDE = 48
TARGETS = ("Red triangle", "Blue square")
COLORS = ("red", "blue", "yellow")
SHAPES = ("triangle", "square", "circle")


@dataclass(frozen=True)
class Scenes:
    images: torch.Tensor
    labels: torch.Tensor
    shapes: torch.Tensor
    masks: torch.Tensor


def scenes(repeats, seed):
    """One object per color. Balance the four combinations of target labels."""
    rng = torch.Generator().manual_seed(seed)
    labels = torch.tensor(list(product((0, 1), repeat=2))).repeat(repeats, 1)
    n = len(labels)
    shapes = torch.randint(3, (n, 3), generator=rng)
    other = torch.randint(2, (n, 2), generator=rng)
    shapes[:, 0] = torch.where(labels[:, 0].bool(), 0, 1 + other[:, 0])
    shapes[:, 1] = torch.where(labels[:, 1].bool(), 1, 2 * other[:, 1])
    # Each object stays inside a separate quadrant.
    centers = torch.tensor(list(product((12, 36), repeat=2)))
    pos = centers[torch.rand(n, 4, generator=rng).argsort(1)[:, :3]]
    pos += torch.randint(-3, 4, pos.shape, generator=rng)
    y, x = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
    dy = y - pos[:, :, 0, None, None]
    dx = x - pos[:, :, 1, None, None]
    masks = torch.where(
        shapes[:, :, None, None] == 0,
        (dy <= 8) & (2 * dx.abs() <= dy + 8),
        torch.where(
            shapes[:, :, None, None] == 1,
            torch.maximum(dx.abs(), dy.abs()) <= 6,
            dx.square() + dy.square() <= 49,
        ),
    )
    palette = torch.tensor([[0.90, 0.10, 0.12], [0.06, 0.28, 0.92], [1.0, 0.80, 0.02]])
    images = 1 - torch.einsum("nohw,oc->nchw", masks.float(), 1 - palette)
    return Scenes(images, labels, shapes, masks)


def fit(seed=17, *, method="ice"):
    """Train two logits and share the fitted concept blocks across both targets."""
    if method not in ("ice", "mcd", *REGION_METHODS):
        raise ValueError("choose ice, mcd, ace or craft")
    with torch.random.fork_rng(), threadpool_limits(2):
        torch.manual_seed(seed)
        train = scenes(192, seed)
        features = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1),
            nn.BatchNorm2d(12),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        head = nn.Linear(32, 2)
        net = nn.Sequential(features, nn.AdaptiveAvgPool2d(1), nn.Flatten(), head)
        opt = torch.optim.Adam(net.parameters(), lr=0.005)
        for _ in range(24):
            for ix in torch.randperm(len(train.images)).split(64):
                opt.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(train.images[ix]), train.labels[ix].float()
                )
                loss.backward()
                opt.step()
        net.eval()
        cuts = [decompose(features, classifier=head, target=t) for t in range(2)]
        reference = train.images[:64]
        if method in REGION_METHODS:
            pairs = fit_regions(cuts, reference, method, seed=seed)
            return net, dict(zip(TARGETS, pairs, strict=True))
        if method == "mcd":
            # Four learned subspaces plus their orthogonal complement.
            # Repeated blank cells would form isolated clusters of rank zero.
            with torch.no_grad():
                cells = features(reference).movedim(1, -1).flatten(0, 2)
            dictionary = fit_subspaces(
                [cells.unique(dim=0)], k=4, rank=2, max_cells=448, seed=seed
            )
        else:
            dictionary = ICE.fit(
                cuts[0], reference, k=5, seed=seed, max_iter=1500
            ).dictionary
        models = {}
        for target, cut in zip(TARGETS, cuts, strict=True):
            if method == "mcd":
                original = MCD(Layer(cut.h), cut.g, dictionary)
                extended = extend_spatial_dictionary(
                    original, kind="mcd", size=(SIDE, SIDE)
                )
            else:
                original = ICE(Layer(cut.h), cut.g, dictionary=dictionary)
                extended = original.extend(
                    FromLocalization(spatial_mean, size=(SIDE, SIDE)),
                    RelevanceFromAttribution(magnitude),
                    CellContributions(),
                    PixelRelevance(),
                )
            models[target] = (original, extended)
        return net, models
