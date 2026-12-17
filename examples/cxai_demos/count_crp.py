"""Channel-conditioned relevance propagation for the Kandinsky counting CNN."""

import torch
from torch.nn import functional as F

from cxai.catalogue.definitions import realization
from cxai.catalogue.rules import saturate
from cxai.catalogue.spatial import capped_sum
from cxai.extensions import extension
from cxai.extensions.compositions import allocate, relevance
from cxai.methods.crp import CRP


def redistribute(x, weight, seed, *, rgb):
    """Bounded RGB rule on [0,1], positive contributions on ReLU outputs.

    Keep the signed seed at each cell. Convolution and normalization offsets
    affect activations but receive no separate spatial share. If a positive
    activation has no supporting products, split it over valid incoming edges.
    """
    parts = [(x, weight.clamp_min(0))]
    if rgb:
        parts.append((1 - x, (-weight).clamp_min(0)))
    mass = sum(F.conv2d(values, kernel, padding=1) for values, kernel in parts)
    empty = mass == 0
    ratio = seed.masked_fill(empty, 0) / mass.masked_fill(empty, 1)
    result = sum(
        values * F.conv_transpose2d(ratio, kernel, padding=1)
        for values, kernel in parts
    )
    if (empty & (seed != 0)).any():
        # Count only actual inputs at an edge of the zero-padded image.
        ones = torch.ones_like(weight)
        degrees = F.conv2d(torch.ones_like(x), ones, padding=1)
        result += F.conv_transpose2d(seed * empty / degrees, ones, padding=1)
    return result


@torch.no_grad()
def to_rgb(features, x, terms):
    """Trace the three Conv–BN–ReLU–MaxPool stages of the counting network."""
    states = []
    state = x[None]
    for j in range(0, len(features), 4):
        conv, bn, relu, pool = features[j : j + 4]
        active = relu(bn(conv(state)))
        pooled, winners = F.max_pool2d(active, pool.kernel_size, return_indices=True)
        scale = bn.weight / (bn.running_var + bn.eps).sqrt()
        states.append((state, conv.weight * scale[:, None, None, None], winners))
        state = pooled
    seed = terms.movedim(-1, 0)[None]
    for index in reversed(range(len(states))):
        values, weights, winners = states[index]
        seed = F.max_unpool2d(seed, winners, 2)
        seed = redistribute(values, weights, seed, rgb=index == 0)
    return seed[0].movedim(0, -1)


@extension
def bounded_channels(method):
    @realization(saturate)
    def activation(field, i):
        return saturate(field.mean())

    @realization(allocate)
    def localize(x, i):
        field = method.native_maps(x)[..., i : i + 1]
        return allocate(field, method.presences(x)[i : i + 1]).squeeze(-1)

    method._install(
        dict(sigma=activation, ell=localize, alpha=capped_sum),
        relevance(method, method.phi, dims=(0, 1)),
    )


def counting_crp(cut):
    """One block per last-layer channel. Keep the classifier bias separate."""

    def to_layer(z):
        return z * cut.g.weight / (z.shape[0] * z.shape[1])

    original = CRP(
        cut.h,
        cut.g,
        channels=len(cut.g.weight),
        to_layer=to_layer,
        to_input=lambda x, terms: to_rgb(cut.h.module, x, terms),
        reference=cut.g.bias,
    )
    return original, bounded_channels(original)
