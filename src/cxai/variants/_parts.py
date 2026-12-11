"""Common product-space assembly for fitted methods with tensor concept blocks."""

import torch

from cxai.catalogue.channels import coordinate, identity
from cxai.catalogue.model import Layer
from cxai.framework import Decomposition
from cxai.inventory import Derived


def collect(values):
    values = tuple(values)
    like = next((v for v in values if isinstance(v, torch.Tensor)), None)
    if like is None:
        return torch.as_tensor(values, dtype=torch.float64)
    return torch.stack(
        [torch.as_tensor(v, device=like.device, dtype=like.dtype) for v in values], -1
    )


def product(h, g, k, **operations):
    return dict(
        model=Decomposition(Layer(h), g),
        k=k,
        split=lambda w: w.unbind(-1),
        collect=collect,
        **operations,
    )


def bottleneck(h, g, k, **operations):
    return product(
        h, g, k, pi=coordinate, **Derived(E=identity, D=identity), **operations
    )
