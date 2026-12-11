"""ResidualSAE at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.positions import position_response
from cxai.catalogue.vector import Suffix
from cxai.inventory import Entry
from cxai.variants._parts import product

X: TypeAlias = Annotated[tuple[str, ...], "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[Tensor, "residual stream token states"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "rectified coefficient per token"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (rectified coefficient per token)"
]


class ResidualSAE(Method[X, Z, Y, W]):
    def __init__(self, h, head, dictionary):
        self.dictionary = dictionary
        probe = dictionary.probe
        super().__init__(
            **product(
                h,
                Suffix(head),
                len(dictionary.analysis),
                pi=probe,
                E=dictionary.encode,
                D=dictionary.decode,
                ell=Entry(
                    OnInputs(
                        position_response, lambda x, i: (dictionary.encode(h(x)), i)
                    ),
                    "published",
                    True,
                ),
            )
        )
