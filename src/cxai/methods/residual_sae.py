"""ResidualSAE at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs, Parameter
from cxai.catalogue.dictionaries import (
    SparseDictionary,
)
from cxai.catalogue.model import Layer
from cxai.catalogue.positions import position_response
from cxai.catalogue.vector import Suffix
from cxai.framework import Realization

X: TypeAlias = Annotated[tuple[str, ...], "TXT", "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[Tensor, "VECG", "residual stream token states"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "NG", "rectified coefficient per token"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (rectified coefficient per token)"
]


class ResidualSAE(Realization[X, Z, Y, W]):
    """Residual SAE.

    Reference:
        https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html

    Family:
        Unsupervised post hoc

    Description:
        Apply the same sparse dictionary at every token in the residual stream. The
        token sequence of coefficients localizes each feature.
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(SparseDictionary)
    h = Layer(extractor)
    g = Suffix(head)
    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
    ell_native = OnInputs(
        position_response, lambda self, x, i: (self.representations(x), i)
    )
