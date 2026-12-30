"""Kandinsky-style color matching with an intervenable, irrelevant diamond."""

from dataclasses import dataclass
from functools import partial

import torch
from torch import nn
from torch.nn.functional import one_hot

from cxai.components import NMF, Layer
from cxai.components.channels import AffineHead
from cxai.components.model import reference_sum
from cxai.components.spatial import GAP
from cxai.components.tokens import class_terms
from cxai.methods import ICE
from cxai.methods.cbm_prob import CBMProbabilities

NAMES = (
    "Two red triangles",
    "Two blue triangles",
    "Different-colored triangles",
    "Orange diamond",
    "Purple diamond",
)
TILE = 24
PALETTE = torch.tensor(
    [
        [0.86, 0.13, 0.25],
        [0.10, 0.35, 0.87],
        [1, 0.54, 0.04],
        [0.52, 0.19, 0.80],
        [0.09, 0.62, 0.48],
    ]
)


@dataclass
class Pairs:
    images: torch.Tensor
    tiles: torch.Tensor
    matches: torch.Tensor
    purple: torch.Tensor


def scenes(layouts, seed):
    """For every layout generate both diamond colors, otherwise pixel-identical."""
    if layouts % 4:
        raise ValueError("use a multiple of four layouts")
    rng = torch.Generator().manual_seed(seed)
    # Tile classes are red and blue triangles, orange and purple diamonds, and circles.
    patterns = torch.tensor([[0, 0], [1, 1], [0, 1], [1, 0]]).repeat(layouts // 4, 1)
    kinds = torch.cat([patterns, torch.tensor([2, 4]).expand(layouts, 2)], dim=1)
    kinds = kinds.gather(1, torch.rand(layouts, 4, generator=rng).argsort(1))
    yy, xx = torch.meshgrid(torch.arange(TILE), torch.arange(TILE), indexing="ij")

    def random(lo, hi):
        return torch.randint(lo, hi, (layouts, 4, 1, 1), generator=rng)

    y, x = yy - random(10, 14), xx - random(10, 14)
    r = random(7, 10)
    s = kinds[:, :, None, None]
    mask = torch.where(
        s < 2,
        (y <= r) & (2 * x.abs() <= y + r),
        torch.where(
            s == 2, x.abs() + y.abs() <= r, x.square() + y.square() <= (r - 1).square()
        ),
    )
    purple = torch.tensor([False, True]).repeat(layouts)
    tiles = kinds.repeat_interleave(2, dim=0)
    tiles += ((tiles == 2) & purple[:, None]).long()
    pixels = 1 - mask.repeat_interleave(2, dim=0)[:, :, :, :, None] * (
        1 - PALETTE[tiles][:, :, None, None, :]
    )
    images = (
        pixels.reshape(-1, 2, 2, TILE, TILE, 3)
        .transpose(2, 3)
        .reshape(-1, TILE * 2, TILE * 2, 3)
    )
    return Pairs(
        images, tiles, (patterns[:, 0] == patterns[:, 1]).repeat_interleave(2), purple
    )


def tiles(images):
    return (
        images.reshape(-1, 2, TILE, 2, TILE, 3)
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(-1, 3, TILE, TILE)
    )


def detect_tiles(net, images):
    """Decode two triangle colors and one diamond from image pixels only."""
    logits = net(tiles(images)).reshape(-1, 4, 5)
    # Each scene has one diamond, one circle and two triangles. Maximize the joint
    # class score under this constraint by enumerating the valid assignments.
    colors = logits[..., :2].max(-1)
    jewel = logits[..., 2:4].max(-1)
    delta = logits[..., 4] - colors.values
    pairs = (jewel.values - colors.values)[:, :, None] + delta[:, None, :]
    pairs.diagonal(dim1=1, dim2=2).fill_(-torch.inf)
    best = pairs.flatten(1).argmax(-1)
    diamond, circle = best // 4, best % 4
    idx = torch.arange(len(best))
    triangle = colors.indices.clone()
    triangle[idx, diamond] = triangle[idx, circle] = 0
    pair = torch.tensor([0, 2, 1])[triangle.sum(-1)]
    parts = torch.stack([pair, 3 + jewel.indices[idx, diamond]], dim=1)
    diamond_mask = one_hot(diamond, 4).bool()
    triangle_mask = ~(diamond_mask | one_hot(circle, 4).bool())
    return one_hot(parts, 5).float(), torch.stack([triangle_mask, diamond_mask], 1)


def predict_parts(net, images):
    return detect_tiles(net, images)[0]


def localizations(net, images):
    """Lift the two detected parts to the four input tiles for each concept axis."""
    parts, masks = detect_tiles(net, images)
    return (parts.transpose(1, 2) @ masks.float()).reshape(-1, 5, 2, 2)


def head_for(x, labels):
    layer = nn.Linear(5, 1, bias=False)
    nn.init.zeros_(layer.weight)
    opt = torch.optim.LBFGS(
        layer.parameters(), max_iter=50, line_search_fn="strong_wolfe"
    )

    def objective():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            layer(x).flatten(), labels.float()
        )
        loss = loss + 0.01 * layer.weight.square().sum()
        loss.backward()
        return loss

    opt.step(objective)
    return layer.weight.detach().flatten()


def fit():
    """Share the trained visual detector. Change only the color correlation for the readout."""
    train = scenes(512, 17)
    with torch.random.fork_rng():
        torch.manual_seed(17)
        net = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(400, 5),
        )
        x, y = tiles(train.images), train.tiles.flatten()
        opt = torch.optim.Adam(net.parameters(), lr=0.004)
        for _ in range(6):
            for batch in torch.randperm(len(x)).split(128):
                opt.zero_grad()
                nn.functional.cross_entropy(net(x[batch]), y[batch]).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            parts = predict_parts(net, train.images)
        biased = train.purple != train.matches
        # Select one image per layout for each head. Within each label, alternate colors.
        balanced = (
            torch.arange(len(train.images)) % 2
            == torch.arange(len(train.images)) // 8 % 2
        )
        heads = {
            key: head_for(parts[mask].sum(1), train.matches[mask])
            for key, mask in [("biased", biased), ("balanced", balanced)]
        }
    return net, heads, train


def methods(net, weight, reference):
    """Use a common positive-class dictionary fitted on the biased training subset."""

    def cells(x):
        return predict_parts(net, x[None]).reshape(1, 2, 5)

    head = AffineHead(weight, 0.0)
    cbm = CBMProbabilities(lambda x: cells(x).sum((0, 1)), head).extend(
        phi=partial(class_terms, weights=weight), rho=reference_sum
    )
    # On a one-hot matrix the most frequent axes solve rank-k NMF exactly.
    axes = (
        predict_parts(net, reference)
        .sum((0, 1))
        .argsort(descending=True, stable=True)[:3]
    )
    ice = ICE(Layer(cells), GAP(2 * weight, 0.0), dictionary=NMF(torch.eye(5)[axes]))
    return {"cbm": (cbm, torch.arange(5)), "ice": (ice, axes)}
