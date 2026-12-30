"""SASA at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.definitions import Parameter
from cxai.components.detectors import norm_map
from cxai.components.dictionaries import (
    GroupDictionary,
)
from cxai.components.localization import BlockDisplay
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Realization
from cxai.spaces import Field, Space

X: TypeAlias = Annotated[tuple[str, ...], Space.TEXT, "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[Tensor, Field(Space.VECTOR), "residual stream token states"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[
    Tensor, Field(Space.COEFFICIENT_GROUP), "group coefficient vectors per token"
]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (group coefficient vectors per token)",
]


class SASA(Realization[X, Z, Y, W]):
    """SASA.

    Each concept is a group of coefficients. Keep the highest-norm groups, decode
    linearly and display group norms at each token.

    Family: Unsupervised post hoc

    Citation: <https://arxiv.org/abs/2606.06333>
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(GroupDictionary)
    h = Layer(extractor)
    g = Suffix(head)
    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
    ell_native = BlockDisplay(norm_map)
