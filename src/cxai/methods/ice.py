"""ICE, NMF variant. Zhang et al. (2021), https://doi.org/10.1609/aaai.v35i13.17389
Authors' implementation: https://github.com/zhangrh93/InvertibleCE
"""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs, Parameter
from cxai.catalogue.fitting import fit_nmf
from cxai.catalogue.model import Layer, ReferenceSum
from cxai.catalogue.rules import coverage
from cxai.catalogue.spatial import (
    GAP,
    NMF,
    MeanContribution,
    mask,
)
from cxai.framework import Realization
from cxai.methods._parts import image_fields

X: TypeAlias = Annotated[Tensor, "IM", "image in the feature extractor’s input layout"]
Z: TypeAlias = Annotated[Tensor, "NONG", "nonnegative latent features (H, W, d)"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "NG", "one nonnegative concept field (H, W)"]
W: TypeAlias = Annotated[Tensor, V, "all k concept fields (H, W, k)"]


class ICE(Realization[X, Z, Y, W]):
    r"""Invertible Concept-based Explanations.

    Reference:
        https://doi.org/10.1609/aaai.v35i13.17389

    Family:
        Unsupervised post hoc

    Description:
        ICE uses one nonnegative dictionary across all grid cells.
        For dictionary row $u_i$ and pooled class weight $w$, the term is
        $\Phi_i=\mathrm{mean}_s(C_i(s))\,w^\top u_i$. Recovery adds the head bias once.
        The thresholded mask loses scale, so its area need not recover the mean coefficient.
    """

    h = Parameter(Layer)
    g = Parameter(GAP)
    dictionary = Parameter(NMF)

    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
    sigma_native = coverage
    ell = OnInputs(
        mask, lambda self, x, i: (self.representations(x)[..., i], self.image_size(x))
    )
    phi = MeanContribution(dictionary.U, g)
    rho = ReferenceSum(g.bias)
    r_native = OnInputs(phi, lambda self, x: (self.representations(x),))

    @classmethod
    def fit(cls, model, inputs, *, k, seed=0, max_iter=500):
        """Fit a nonnegative dictionary on selected examples of the target class."""
        dictionary = fit_nmf(
            image_fields(model, inputs), k, seed=seed, max_iter=max_iter
        )
        return cls(Layer(model.h), model.g, dictionary=dictionary)
