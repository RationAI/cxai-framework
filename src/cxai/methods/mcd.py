"""MCD at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.components.definitions import OnInputs, Parameter
from cxai.components.detectors import (
    component_terms,
    concept_cam,
    relative_norm,
)
from cxai.components.dictionaries import Subspaces
from cxai.components.fitting import fit_subspaces
from cxai.components.model import Layer, ReferenceSum
from cxai.components.spatial import GAP, SpatialTerms
from cxai.framework import Realization
from cxai.methods._parts import image_fields
from cxai.spaces import Field, Space

X: TypeAlias = Annotated[
    Tensor, Space.IMAGE, "image in the feature extractor’s input layout"
]
Z: TypeAlias = Annotated[Tensor, Field(Space.VECTOR), "spatial feature tensor"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[
    Tensor, Field(Space.SUBSPACE), "field of ambient component vectors"
]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (field of ambient component vectors)",
]


class MCD(Realization[X, Z, Y, W]):
    """MCD.

    MCD decomposes each cell into subspace components and a residual.
    Adding the residual makes reconstruction exact. Each term averages
    the dot product of the cell component and the class weight over cells.
    The displayed norm uses a scale from the full state, so it can depend on other blocks.

    Family: Unsupervised post hoc

    Citation: <https://openreview.net/forum?id=KxBQPz7HKh>
    """

    h = Parameter(Layer)
    g = Parameter(GAP)
    dictionary = Parameter(Subspaces)

    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
    phi = SpatialTerms(g, D)
    rho = ReferenceSum(g.bias)
    r_native = OnInputs(phi, lambda self, x: (self.representations(x),))

    def validate_parameters(self):
        if len(self.dictionary.factors[0][0]) != len(self.g.weight):
            raise ValueError(
                "the subspaces and head must use the same feature channels"
            )

    ell_native = OnInputs(
        relative_norm,
        lambda self, x, i: (
            self.representations(x)[..., i],
            self.latent(x),
            self.image_size(x),
        ),
    )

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
