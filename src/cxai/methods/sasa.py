"""SASA at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs, Parameter
from cxai.catalogue.detectors import norm_map
from cxai.catalogue.dictionaries import (
    GroupDictionary,
)
from cxai.catalogue.model import Layer
from cxai.catalogue.vector import Suffix
from cxai.framework import Realization

X: TypeAlias = Annotated[tuple[str, ...], "TXT", "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[Tensor, "VECG", "residual stream token states"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "BiG", "group coefficient vectors per token"]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (group coefficient vectors per token)",
]


class SASA(Realization[X, Z, Y, W]):
    """SASA.

    Reference:
        https://arxiv.org/abs/2606.06333

    Family:
        Unsupervised post hoc

    Description:
        Each concept is a group of coefficients. Keep the highest-norm groups, decode
        linearly and display group norms at each token.
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(GroupDictionary)
    h = Layer(extractor)
    g = Suffix(head)
    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
    ell_native = OnInputs(norm_map, lambda self, x, i: (self.C_i(x, i),))
