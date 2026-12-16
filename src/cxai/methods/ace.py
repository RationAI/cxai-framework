"""ACE at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.detectors import density_sensitivity
from cxai.catalogue.rules import union
from cxai.catalogue.vector import Suffix, positive_sensitivity, score_gradient
from cxai.methods._parts import product
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "whole-image latent vector"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "signed separator score"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (signed separator score)"
]


class ACE(Realization[X, Z, Y, W]):
    def __init__(self, h, head, separators, *, segments=None):
        self.separators = separators
        test = OnInputs(
            positive_sensitivity,
            lambda x: (separators.directions @ score_gradient(head, h(x)),),
        )
        super().__init__(
            **product(
                h,
                Suffix(head),
                len(separators.offsets),
                native_relevance=OnInputs(
                    density_sensitivity,
                    lambda x: (
                        score_gradient(head, h(x)),
                        self.separators.directions,
                    ),
                ),
                pi=separators.probe,
                **(
                    dict(ell=OnInputs.after(union, segments))
                    if segments is not None
                    else {}
                ),
                r=test,
            )
        )
