"""MCD at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.catalogue.definitions import OnInputs, Parameter, realization
from cxai.catalogue.detectors import (
    ComponentMeans,
    component_terms,
    concept_cam,
    norm_map,
    resize,
)
from cxai.catalogue.dictionaries import Subspaces
from cxai.catalogue.fitting import fit_subspaces
from cxai.catalogue.model import Layer, ReferenceSum
from cxai.catalogue.spatial import GAP
from cxai.framework import Realization
from cxai.methods._parts import image_fields

X: TypeAlias = Annotated[Tensor, "IM", "image in the feature extractor’s input layout"]
Z: TypeAlias = Annotated[Tensor, "VECG", "spatial feature tensor"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "HiG", "field of ambient component vectors"]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (field of ambient component vectors)",
]


class MCD(Realization[X, Z, Y, W]):
    r"""Multi-dimensional Concept Discovery.

    Reference:
        https://openreview.net/forum?id=KxBQPz7HKh

    Family:
        Unsupervised post hoc

    Description:
        MCD decomposes each cell into subspace components and a residual.
        The residual $z-\sum_i P_i z$ makes the sum decoder exact. Each term averages
        $w^\top C_i(s)$ over cells, using the same pooled class weight $w$.
        The displayed norm uses a scale from the full state, so it can depend on other blocks.
    """

    h = Parameter(Layer)
    g = Parameter(GAP)
    dictionary = Parameter(Subspaces)

    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
    phi = ComponentMeans(g.weight)
    rho = ReferenceSum(g.bias)
    r_native = OnInputs(phi, lambda self, x: (self.representations(x),))

    def validate_parameters(self):
        if len(self.dictionary.factors[0][0]) != len(self.g.weight):
            raise ValueError(
                "the subspaces and head must use the same feature channels"
            )

    @realization(norm_map)
    def ell_native(self, x, i):
        maximum = self.latent(x).norm(dim=-1).max()
        v = norm_map(self.representations(x)[..., i])
        return resize(v / torch.where(maximum > 0, maximum, 1), self.image_size(x))

    @realization(concept_cam)
    def ell_attr(self, x):
        fields = component_terms(self.representations(x), weight=self.g.weight)
        return torch.stack(
            [concept_cam(v, self.image_size(x)) for v in fields.unbind(-1)], -1
        )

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
        return cls(Layer(model.h), model.g, spaces)
