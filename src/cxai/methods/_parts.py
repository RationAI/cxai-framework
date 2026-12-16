"""Common product-space assembly for fitted methods with tensor concept blocks."""

import torch

from cxai.catalogue.channels import coordinate, identity
from cxai.catalogue.definitions import realization
from cxai.catalogue.model import Layer
from cxai.catalogue.spatial import GAP, stack_concepts
from cxai.catalogue.tokens import class_terms
from cxai.framework import Decomposition


def term_importance(h, phi, *, absolute=False):
    @realization(class_terms)
    def importance(x):
        terms = phi(h(x))
        return terms.abs() if absolute else terms

    return importance


def product(h, g, k, **operations):
    return dict(
        model=Decomposition(h if isinstance(h, Layer) else Layer(h), g),
        k=k,
        split=lambda w: w.unbind(-1),
        collect=stack_concepts,
        **operations,
    )


def bottleneck(h, g, k, **operations):
    return product(h, g, k, pi=coordinate, E=identity, D=identity, **operations)


def image_fields(model, inputs):
    if not isinstance(model.g, GAP):
        raise ValueError("this image realization requires a pooled affine head")
    for x in inputs:
        with torch.no_grad():
            z = model.h(x)
        if z.ndim != 3 or z.shape[-1] != len(model.g.weight):
            raise ValueError("expected H × W × channels at the selected layer")
        yield z
