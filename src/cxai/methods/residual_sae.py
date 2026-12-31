"""ResidualSAE at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import identity
from cxai.components.definitions import Parameter
from cxai.components.dictionaries import (
    SparseDictionary,
)
from cxai.components.fitting import fit_sparse_autoencoder
from cxai.components.localization import BlockDisplay
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Method
from cxai.spaces import Field, Space


class ResidualSAE(Method):
    """Residual SAE.

    Apply the same sparse dictionary at every token in the residual stream. The
    token sequence of coefficients localizes each feature.

    Family: Unsupervised post hoc

    Citation: <https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html>
    """

    X = Space.TEXT
    Y = Space.LOGIT
    Z = Field(Space.VECTOR)
    Vi = Field(Space.NONNEGATIVE)

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    dictionary = Parameter(SparseDictionary)
    h = Layer(extractor)
    g = Suffix(head)
    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
    ell_native = BlockDisplay(identity)

    def __init__(
        self, extractor: Callable, head: Callable, dictionary: SparseDictionary
    ):
        super().__init__(extractor=extractor, head=head, dictionary=dictionary)

    @classmethod
    def fit(cls, model, inputs, *, k, **options):
        """Learn a shared sparse dictionary from the frozen token states."""
        dictionary = fit_sparse_autoencoder(model.latent(inputs), k, **options)
        return cls(model.h, model.g, dictionary)

    def fit_state(self):
        return self.dictionary.state_dict()

    @classmethod
    def from_fit_state(cls, model, state):
        return cls(model.h, model.g, SparseDictionary(**state))
