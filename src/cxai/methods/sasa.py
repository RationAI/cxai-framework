"""SASA at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.detectors import norm_map
from cxai.catalogue.vector import Suffix
from cxai.methods._parts import product
from cxai.realization import Realization

X: TypeAlias = Annotated[tuple[str, ...], "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[Tensor, "residual stream token states"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "group coefficient vectors per token"]
W: TypeAlias = Annotated[
    Tensor,
    "product of k blocks on the final axis (group coefficient vectors per token)",
]


class SASA(Realization[X, Z, Y, W]):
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
                native_localization=OnInputs(norm_map, lambda x, i: (probe(h(x), i),)),
            )
        )
