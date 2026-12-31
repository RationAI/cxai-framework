"""ICE, NMF variant. Zhang et al. (2021), https://doi.org/10.1609/aaai.v35i13.17389
Authors' implementation: https://github.com/zhangrh93/InvertibleCE
"""

from cxai.components.definitions import OnInputs, Parameter
from cxai.components.fitting import fit_nmf
from cxai.components.localization import ImageDisplay
from cxai.components.model import Layer, ReferenceSum
from cxai.components.rules import coverage
from cxai.components.spatial import (
    GAP,
    NMF,
    SpatialTerms,
    mask,
)
from cxai.framework import Method
from cxai.methods._parts import image_fields
from cxai.spaces import Field, Space


class ICE(Method):
    """ICE NMF.

    ICE uses one nonnegative dictionary across all grid cells.
    Each term multiplies the mean coefficient by the dot product of the
    dictionary row and the class weight. Recovery adds the bias once.
    The thresholded mask loses scale, so its area need not recover the mean coefficient.

    Family: Unsupervised post hoc

    Citation: <https://doi.org/10.1609/aaai.v35i13.17389>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Field(Space.NONNEGATIVE_VECTOR)
    Vi = Field(Space.NONNEGATIVE)

    h = Parameter(Layer)
    g = Parameter(GAP)
    dictionary = Parameter(NMF)

    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
    sigma_native = coverage
    ell = ImageDisplay(mask)
    phi = SpatialTerms(g, D)
    rho = ReferenceSum(g.bias)
    r_native = OnInputs(phi, lambda self, x: (self.representations(x),))

    def __init__(self, h: Layer, g: GAP, dictionary: NMF):
        super().__init__(h=h, g=g, dictionary=dictionary)

    def validate_parameters(self):
        if self.dictionary.U.shape[1] != len(self.g.weight):
            raise ValueError(
                "dictionary and head must use the same number of feature channels"
            )

    @classmethod
    def fit(cls, model, inputs, *, k, seed=0, max_iter=500):
        """Fit a nonnegative dictionary on selected examples of the target class."""
        dictionary = fit_nmf(
            image_fields(model, inputs), k, seed=seed, max_iter=max_iter
        )
        return cls(Layer(model.h), model.g, dictionary=dictionary)

    def fit_state(self):
        return self.dictionary.state_dict()

    @classmethod
    def from_fit_state(cls, model, state):
        return cls(Layer(model.h), model.g, NMF(**state))
