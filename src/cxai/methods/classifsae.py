"""ClassifSAE at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.definitions import OnInputs, Parameter
from cxai.components.dictionaries import (
    TopKDictionary,
)
from cxai.components.model import Layer
from cxai.components.positions import identity_readout
from cxai.components.rules import detector_ig
from cxai.components.vector import Suffix
from cxai.framework import Method
from cxai.spaces import Space


class ClassifSAE(Method):
    """ClassifSAE.

    Extract top-k coordinates from the selected state. The remaining context stays
    outside the concept representation. Integrated gradients use a zero embedding
    baseline.

    Family: Unsupervised post hoc

    Citation: <https://aclanthology.org/2026.findings-eacl.129/>
    """

    X = Space.TEXT
    Y = Space.LOGIT
    Z = Space.WITH_CONTEXT
    Vi = Space.NONNEGATIVE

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

    def __init__(
        self,
        extractor: Callable,
        head: Callable,
        dictionary: TopKDictionary,
        embeddings: Callable,
        selected_state: Callable,
    ):
        super().__init__(
            extractor=extractor,
            head=head,
            dictionary=dictionary,
            embeddings=embeddings,
            selected_state=selected_state,
            bound=dict(ell_native=self.ell_native),
        )

    def ell_native(self, x, i):
        values = self.embeddings(x)

        def score(v):
            return self.dictionary.probe(self.selected_state(v), i)

        return detector_ig(score, values, values.new_zeros(values.shape)).sum(-1)
