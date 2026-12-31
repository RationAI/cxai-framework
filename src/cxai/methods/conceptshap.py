"""ConceptSHAP at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.definitions import Parameter
from cxai.components.dictionaries import (
    SimilarityDictionary,
)
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Method
from cxai.spaces import Field, Space


class ConceptSHAP(Method):
    """ConceptSHAP.

    Encode each cell by thresholded concept similarities and apply the fitted
    reconstruction network.

    Family: Unsupervised post hoc

    Citation: <https://papers.nips.cc/paper_files/paper/2020/file/ecb287ff763c169694f682af52c1f309-Paper.pdf>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Field(Space.VECTOR)
    Vi = Field(Space.UNIT_INTERVAL)

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(SimilarityDictionary)
    h = Layer(extractor)
    g = Suffix(head)
    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode

    def __init__(
        self, extractor: Callable, head: Callable, dictionary: SimilarityDictionary
    ):
        super().__init__(extractor=extractor, head=head, dictionary=dictionary)
