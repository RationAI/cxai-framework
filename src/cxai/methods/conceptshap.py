"""ConceptSHAP at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import Parameter
from cxai.catalogue.dictionaries import (
    SimilarityDictionary,
)
from cxai.catalogue.model import Layer
from cxai.catalogue.vector import Suffix
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "VECG", "field of latent vectors"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "IG", "thresholded coefficient field"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (thresholded coefficient field)"
]


class ConceptSHAP(Realization[X, Z, Y, W]):
    """ConceptSHAP.

    Reference:
        https://papers.nips.cc/paper_files/paper/2020/file/ecb287ff763c169694f682af52c1f309-Paper.pdf

    Family:
        Unsupervised post hoc

    Description:
        Encode each cell by thresholded concept similarities and apply the fitted
        reconstruction network.
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(SimilarityDictionary)
    h = Layer(extractor)
    g = Suffix(head)
    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
