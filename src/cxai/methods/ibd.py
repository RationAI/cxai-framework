"""IBD at the fitted inference decomposition."""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.catalogue.definitions import OnInputs, Parameter, realization
from cxai.catalogue.detectors import (
    concept_cam,
    relative_display,
    resize,
)
from cxai.catalogue.model import Layer
from cxai.catalogue.spatial import GAP
from cxai.catalogue.tokens import class_terms
from cxai.catalogue.vector import AffineProbes
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "VECG", "spatial feature tensor"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "RG", "directional response field"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (directional response field)"
]


class IBD(Realization[X, Z, Y, W]):
    """IBD.

    Reference:
        https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Antonio_Torralba_Interpretable_Basis_Decomposition_ECCV_2018_paper.pdf

    Family:
        Supervised post hoc

    Description:
        Project each cell onto the concept directions, then weight their means. The
        omitted residual of the class direction prevents recovery from these terms
        alone.
    """

    extractor = Parameter(Callable)
    g = Parameter(GAP)
    bank = Parameter(AffineProbes)
    weights = Parameter(Tensor)
    h = Layer(extractor)
    k = bank.k
    pi = bank.probe
    phi = OnInputs(
        partial(class_terms, weights=weights), lambda self, w: (w.mean((0, 1)),)
    )
    r_native = OnInputs(phi, lambda self, x: (self.representations(x),))

    def validate_parameters(self):
        if len(self.weights) != self.bank.k:
            raise ValueError("expected one class coefficient per direction")

    @realization(relative_display)
    def ell_native(self, x, i):
        return resize(self.representations(x)[..., i], x.shape[:2])

    @realization(concept_cam)
    def ell_attr(self, x):
        fields = self.bank(self.latent(x)) * self.weights
        return torch.stack([concept_cam(v, x.shape[:2]) for v in fields.unbind(-1)], -1)
