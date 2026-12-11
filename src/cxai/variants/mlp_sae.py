"""MLPSAE at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.positions import position_response
from cxai.catalogue.vector import Suffix
from cxai.inventory import Entry
from cxai.variants._parts import product

X: TypeAlias = Annotated[tuple[str, ...], "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[
    tuple[Tensor, Tensor], "MLP activation field plus residual context"
]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "rectified coefficient per token"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (rectified coefficient per token)"
]


class MLPSAE(Method[X, Z, Y, W]):
    def __init__(self, h, head, dictionary):
        self.dictionary = dictionary
        probe = OnInputs(dictionary.probe, lambda z, i: (z[0], i))
        super().__init__(
            **product(
                h,
                Suffix(head),
                len(dictionary.analysis),
                pi=probe,
                ell=Entry(
                    OnInputs(
                        position_response, lambda x, i: (dictionary.encode(h(x)[0]), i)
                    ),
                    "published",
                    True,
                ),
            )
        )
