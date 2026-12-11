"""ACE at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.vector import Suffix, positive_sensitivity, score_gradient
from cxai.inventory import Published
from cxai.variants._parts import product

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "whole-image latent vector"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "signed separator score"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (signed separator score)"
]


class ACE(Method[X, Z, Y, W]):
    def __init__(self, h, head, separators):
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
                pi=separators.probe,
                **Published(target="f", r=test),
            )
        )
