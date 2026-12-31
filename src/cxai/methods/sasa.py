"""SASA at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.definitions import Parameter
from cxai.components.detectors import norm_map
from cxai.components.dictionaries import (
    GroupDictionary,
)
from cxai.components.localization import BlockDisplay
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Method
from cxai.spaces import Field, Space


class SASA(Method):
    """SASA.

    Each concept is a group of coefficients. Keep the highest-norm groups, decode
    linearly and display group norms at each token.

    Family: Unsupervised post hoc

    Citation: <https://arxiv.org/abs/2606.06333>
    """

    X = Space.TEXT
    Y = Space.LOGIT
    Z = Field(Space.VECTOR)
    Vi = Field(Space.COEFFICIENT_GROUP)

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(GroupDictionary)
    h = Layer(extractor)
    g = Suffix(head)
    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
    ell_native = BlockDisplay(norm_map)

    def __init__(
        self, extractor: Callable, head: Callable, dictionary: GroupDictionary
    ):
        super().__init__(extractor=extractor, head=head, dictionary=dictionary)
