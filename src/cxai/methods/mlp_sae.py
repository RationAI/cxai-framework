"""MLPSAE at the fitted inference decomposition."""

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
Z: TypeAlias = Annotated[
    tuple[Tensor, Tensor], "AUX", "MLP activation field plus residual context"
]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "NG", "rectified coefficient per token"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (rectified coefficient per token)"
]


class MLPSAE(Realization[X, Z, Y, W]):
    """MLP SAE.

    Reference:
        https://transformer-circuits.pub/2023/monosemantic-features/index.html

    Family:
        Unsupervised post hoc

    Description:
        Encode the MLP activations at each token. The residual stream is an additional
        input to the head, so the dictionary alone does not decode its full input.
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(SparseDictionary)
    h = Layer(extractor)
    g = Suffix(head)

    k = dictionary.k
    pi = OnInputs(dictionary.probe, lambda self, z, i: (z[0], i))
    ell_native = OnInputs(
        position_response, lambda self, x, i: (self.representations(x), i)
    )
