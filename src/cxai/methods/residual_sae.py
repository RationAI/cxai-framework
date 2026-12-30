"""ResidualSAE at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import identity
from cxai.components.definitions import Parameter
from cxai.components.dictionaries import (
    SparseDictionary,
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
    Tensor, Field(Space.NONNEGATIVE), "rectified coefficient per token"
]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (rectified coefficient per token)"
]


class ResidualSAE(Realization[X, Z, Y, W]):
    """Residual SAE.

    Apply the same sparse dictionary at every token in the residual stream. The
    token sequence of coefficients localizes each feature.

    Family: Unsupervised post hoc

    Citation: <https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html>
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(SparseDictionary)
    h = Layer(extractor)
    g = Suffix(head)
    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
    ell_native = BlockDisplay(identity)
