"""IBD at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.components.definitions import OnInputs, Parameter
from cxai.components.detectors import (
    ProjectedTerms,
    concept_cam,
    resize,
)
from cxai.components.localization import AlignedDisplay
from cxai.components.model import Layer
from cxai.components.spatial import GAP
from cxai.components.vector import AffineProbes
from cxai.framework import Realization
from cxai.spaces import Field, Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Field(Space.VECTOR), "spatial feature tensor"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Field(Space.REAL), "directional response field"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (directional response field)"
]


class IBD(Realization[X, Z, Y, W]):
    """IBD.

    Project each cell onto the concept directions, then weight their means. The
    omitted residual of the class direction prevents recovery from these terms
    alone.

    Family: Supervised post hoc

    Citation: <https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Antonio_Torralba_Interpretable_Basis_Decomposition_ECCV_2018_paper.pdf>
    """

    extractor = Parameter(Callable)
    g = Parameter(GAP)
    bank = Parameter(AffineProbes)
    weights = Parameter(Tensor)
    h = Layer(extractor)
    k = bank.k
    pi = bank.probe
    phi = ProjectedTerms(weights)
    r_native = OnInputs(phi, lambda self, x: (self.representations(x),))

    def validate_parameters(self):
        if len(self.weights) != self.bank.k:
            raise ValueError("expected one class coefficient per direction")

    ell_native = AlignedDisplay(resize)

    def ell_attr(self, x):
        fields = self.bank(self.latent(x)) * self.weights
        return torch.stack([concept_cam(v, x.shape[:2]) for v in fields.unbind(-1)], -1)
