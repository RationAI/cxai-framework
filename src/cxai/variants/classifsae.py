"""ClassifSAE at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.vector import Suffix
from cxai.variants._parts import product

X: TypeAlias = Annotated[tuple[str, ...], "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[
    tuple[Tensor, Tensor], "selected token vector plus surrounding token states"
]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "selected rectified coefficient"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (selected rectified coefficient)"
]


class ClassifSAE(Method[X, Z, Y, W]):
    def __init__(self, h, head, dictionary):
        self.dictionary = dictionary
        probe = OnInputs(dictionary.probe, lambda z, i: (z[0], i))
        super().__init__(
            **product(
                h,
                Suffix(head),
                len(dictionary.analysis),
                pi=probe,
            )
        )
