"""ICE, NMF variant. Zhang et al. (2021), https://doi.org/10.1609/aaai.v35i13.17389
Authors' implementation: https://github.com/zhangrh93/InvertibleCE
"""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.fitting import fit_nmf
from cxai.catalogue.model import Layer, reference_sum
from cxai.catalogue.rules import coverage
from cxai.catalogue.spatial import (
    GAP,
    NMF,
    MeanContribution,
    mask,
)
from cxai.framework import Decomposition
from cxai.methods._parts import image_fields
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "image in the feature extractor’s input layout"]
Z: TypeAlias = Annotated[Tensor, "nonnegative latent features (H, W, d)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one nonnegative concept field (H, W)"]
W: TypeAlias = Annotated[Tensor, "all k concept fields (H, W, k)"]


class ICE(Realization[X, Z, Y, W]):
    """NMF variant of ICE for the logit selected by a pooled class head."""

    @classmethod
    def fit(cls, model, inputs, *, k, seed=0, max_iter=500):
        """Fit a nonnegative dictionary on selected examples of the target class."""
        dictionary = fit_nmf(
            image_fields(model, inputs), k, seed=seed, max_iter=max_iter
        )
        return cls(model.h, model.g, dictionary=dictionary)

    def __init__(
        self,
        h: Callable[[X], Z],
        head: GAP,
        *,
        dictionary: Tensor | NMF,
    ) -> None:
        """Fix the model decomposition and the k × d dictionary of concept directions."""
        nmf = dictionary if isinstance(dictionary, NMF) else NMF(dictionary)
        contribution = MeanContribution(nmf.U, head)

        super().__init__(
            model=Decomposition(Layer(h), head),
            autoencoder=nmf,
            phi=contribution,
            rho=partial(reference_sum, reference=head.bias),
            native_activation=coverage,
            native_relevance=OnInputs.after(contribution, self.representations),
            ell=OnInputs(
                mask, lambda x, i: (self.representations(x)[..., i], self.image_size(x))
            ),
        )
