"""IBD at the fitted inference decomposition."""

from collections.abc import Callable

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
from cxai.framework import Method
from cxai.spaces import Field, Space


class IBD(Method):
    """IBD.

    Project each cell onto the concept directions, then weight their means. The
    omitted residual of the class direction prevents recovery from these terms
    alone.

    Family: Supervised post hoc

    Citation: <https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Antonio_Torralba_Interpretable_Basis_Decomposition_ECCV_2018_paper.pdf>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Field(Space.VECTOR)
    Vi = Field(Space.REAL)

    extractor = Parameter(Callable)
    g = Parameter(GAP)
    bank = Parameter(AffineProbes)
    weights = Parameter(Tensor)
    h = Layer(extractor)
    k = bank.k
    pi = bank.probe
    phi = ProjectedTerms(weights)
    r_native = OnInputs(phi, lambda self, x: (self.representations(x),))

    def __init__(
        self, extractor: Callable, g: GAP, bank: AffineProbes, weights: Tensor
    ):
        super().__init__(
            extractor=extractor,
            g=g,
            bank=bank,
            weights=weights,
            bound=dict(ell_attr=self.ell_attr),
        )

    def validate_parameters(self):
        if len(self.weights) != self.bank.k:
            raise ValueError("expected one class coefficient per direction")

    ell_native = AlignedDisplay(resize)

    def ell_attr(self, x):
        fields = self.bank(self.latent(x)) * self.weights
        return torch.stack([concept_cam(v, x.shape[:2]) for v in fields.unbind(-1)], -1)
