"""ConceptSHAP at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.vector import Suffix
from cxai.variants._parts import product

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "field of latent vectors"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "thresholded coefficient field"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (thresholded coefficient field)"
]


class ConceptSHAP(Method[X, Z, Y, W]):
    def __init__(self, h, head, dictionary):
        super().__init__(
            **product(
                h,
                Suffix(head),
                len(dictionary.directions),
                pi=dictionary.probe,
                E=dictionary.encode,
                D=dictionary.decode,
            )
        )
