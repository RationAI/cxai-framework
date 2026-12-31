"""MLPSAE at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import identity
from cxai.components.definitions import OnInputs, Parameter
from cxai.components.dictionaries import (
    SparseDictionary,
)
from cxai.components.localization import BlockDisplay
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Method
from cxai.spaces import Field, Space


class MLPSAE(Method):
    """MLP SAE.

    Encode the MLP activations at each token. The residual stream is an additional
    input to the head, so the dictionary alone does not decode its full input.

    Family: Unsupervised post hoc

    Citation: <https://transformer-circuits.pub/2023/monosemantic-features/index.html>
    """

    X = Space.TEXT
    Y = Space.LOGIT
    Z = Space.WITH_CONTEXT
    Vi = Field(Space.NONNEGATIVE)

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(SparseDictionary)
    h = Layer(extractor)
    g = Suffix(head)

    k = dictionary.k
    pi = OnInputs(dictionary.probe, lambda self, z, i: (z[0], i))
    ell_native = BlockDisplay(identity)

    def __init__(
        self, extractor: Callable, head: Callable, dictionary: SparseDictionary
    ):
        super().__init__(extractor=extractor, head=head, dictionary=dictionary)
