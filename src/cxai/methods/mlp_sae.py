"""MLPSAE at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import identity
from cxai.components.definitions import OnInputs, Parameter
from cxai.components.dictionaries import (
    SparseDictionary,
)
from cxai.components.localization import BlockDisplay
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Realization
from cxai.spaces import Field, Space

X: TypeAlias = Annotated[tuple[str, ...], Space.TEXT, "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[
    tuple[Tensor, Tensor],
    Space.WITH_CONTEXT,
    "MLP activation field plus residual context",
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[
    Tensor, Field(Space.NONNEGATIVE), "rectified coefficient per token"
]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (rectified coefficient per token)"
]


class MLPSAE(Realization[X, Z, Y, W]):
    """MLP SAE.

    Encode the MLP activations at each token. The residual stream is an additional
    input to the head, so the dictionary alone does not decode its full input.

    Family: Unsupervised post hoc

    Citation: <https://transformer-circuits.pub/2023/monosemantic-features/index.html>
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(SparseDictionary)
    h = Layer(extractor)
    g = Suffix(head)

    k = dictionary.k
    pi = OnInputs(dictionary.probe, lambda self, z, i: (z[0], i))
    ell_native = BlockDisplay(identity)
