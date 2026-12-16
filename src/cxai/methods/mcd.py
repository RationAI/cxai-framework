"""MCD at the fitted inference decomposition."""

from functools import partial
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.detectors import (
    component_means,
    component_terms,
    concept_cam,
    norm_map,
    resize,
)
from cxai.catalogue.fitting import fit_subspaces
from cxai.catalogue.model import Layer, reference_sum
from cxai.framework import Decomposition
from cxai.methods._parts import image_fields
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "image in the feature extractor’s input layout"]
Z: TypeAlias = Annotated[Tensor, "spatial feature tensor"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "field of ambient component vectors"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (field of ambient component vectors)"
]


class MCD(Realization[X, Z, Y, W]):
    @classmethod
    def fit(cls, model, inputs, *, k, rank=1, seed=0, max_cells=512, sparsity=5):
        """Discover k subspaces and retain the orthogonal residual as an extra block."""
        spaces = fit_subspaces(
            image_fields(model, inputs),
            k,
            rank=rank,
            seed=seed,
            max_cells=max_cells,
            sparsity=sparsity,
        )
        return cls(model.h, model.g, spaces)

    def __init__(self, h, head, components):
        phi = partial(component_means, weight=head.weight)

        @realization(norm_map)
        def ell(x, i):
            z = self.latent(x)
            maximum = z.norm(dim=-1).max()
            v = self.representations(x)[..., i].norm(dim=-1)
            return resize(v / torch.where(maximum > 0, maximum, 1), self.image_size(x))

        @realization(concept_cam)
        def maps(x):
            fields = component_terms(self.representations(x), weight=head.weight)
            return torch.stack(
                [concept_cam(v, self.image_size(x)) for v in fields.unbind(-1)], -1
            )

        super().__init__(
            model=Decomposition(Layer(h), head),
            autoencoder=components,
            native_localization=ell,
            native_relevance=OnInputs.after(phi, self.representations),
            phi=phi,
            ell_attr=maps,
            rho=partial(reference_sum, reference=head.bias),
        )
