"""ClassifSAE at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs, Parameter, realization
from cxai.catalogue.dictionaries import (
    TopKDictionary,
)
from cxai.catalogue.model import Layer
from cxai.catalogue.positions import identity_readout
from cxai.catalogue.rules import detector_ig
from cxai.catalogue.vector import Suffix
from cxai.framework import Realization

X: TypeAlias = Annotated[tuple[str, ...], "TXT", "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[
    tuple[Tensor, Tensor], "AUX", "selected token vector plus surrounding token states"
]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "N", "selected rectified coefficient"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (selected rectified coefficient)"
]


class ClassifSAE(Realization[X, Z, Y, W]):
    """ClassifSAE.

    Reference:
        https://aclanthology.org/2026.findings-eacl.129/

    Family:
        Unsupervised post hoc

    Description:
        Extract top-k coordinates from the selected state. The remaining context stays
        outside the concept representation. Integrated gradients use a zero embedding
        baseline.
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(TopKDictionary)
    embeddings = Parameter(Callable)
    selected_state = Parameter(Callable)
    h = Layer(extractor)
    g = Suffix(head)

    k = dictionary.k
    pi = OnInputs(dictionary.probe, lambda self, z, i: (z[0], i))
    sigma_native = identity_readout

    @realization(detector_ig)
    def ell_native(self, x, i):
        values = self.embeddings(x)

        def score(v):
            return self.dictionary.probe(self.selected_state(v), i)

        return detector_ig(score, values, values.new_zeros(values.shape)).sum(-1)
