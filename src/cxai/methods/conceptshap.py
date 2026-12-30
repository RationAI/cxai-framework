"""ConceptSHAP at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.definitions import Parameter
from cxai.components.dictionaries import (
    SimilarityDictionary,
)
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Realization
from cxai.spaces import Field, Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Field(Space.VECTOR), "field of latent vectors"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[
    Tensor, Field(Space.UNIT_INTERVAL), "thresholded coefficient field"
]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (thresholded coefficient field)"
]


class ConceptSHAP(Realization[X, Z, Y, W]):
    """ConceptSHAP.

    Encode each cell by thresholded concept similarities and apply the fitted
    reconstruction network.

    Family: Unsupervised post hoc

    Citation: <https://papers.nips.cc/paper_files/paper/2020/file/ecb287ff763c169694f682af52c1f309-Paper.pdf>
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(SimilarityDictionary)
    h = Layer(extractor)
    g = Suffix(head)
    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
