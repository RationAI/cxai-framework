"""ClassifSAE at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.definitions import OnInputs, Parameter
from cxai.components.dictionaries import (
    TopKDictionary,
)
from cxai.components.model import Layer
from cxai.components.positions import identity_readout
from cxai.components.rules import detector_ig
from cxai.components.vector import Suffix
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[tuple[str, ...], Space.TEXT, "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[
    tuple[Tensor, Tensor],
    Space.WITH_CONTEXT,
    "selected token vector plus surrounding token states",
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.NONNEGATIVE, "selected rectified coefficient"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (selected rectified coefficient)"
]


class ClassifSAE(Realization[X, Z, Y, W]):
    """ClassifSAE.

    Extract top-k coordinates from the selected state. The remaining context stays
    outside the concept representation. Integrated gradients use a zero embedding
    baseline.

    Family: Unsupervised post hoc

    Citation: <https://aclanthology.org/2026.findings-eacl.129/>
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

    def ell_native(self, x, i):
        values = self.embeddings(x)

        def score(v):
            return self.dictionary.probe(self.selected_state(v), i)

        return detector_ig(score, values, values.new_zeros(values.shape)).sum(-1)
