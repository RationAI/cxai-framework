"""ICE, NMF variant. Zhang et al. (2021), https://doi.org/10.1609/aaai.v35i13.17389
Authors' implementation: https://github.com/zhangrh93/InvertibleCE
"""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.model import Layer, reference_sum
from cxai.catalogue.spatial import (
    GAP,
    NMF,
    MeanContribution,
    field_localizator,
    mask,
    stack_concepts,
)
from cxai.framework import ConceptAutoencoder, Decomposition
from cxai.inventory import Published

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "nonnegative latent features (H, W, d)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one nonnegative concept field (H, W)"]
W: TypeAlias = Annotated[Tensor, "all k concept fields (H, W, k)"]


class ICE(Method[X, Z, Y, W]):
    """NMF variant of ICE for the logit selected by a pooled class head."""

    def __init__(
        self,
        h: Callable[[X], Z],
        head: GAP,
        *,
        dictionary: Tensor,
    ) -> None:
        """Fix the model decomposition and the k × d dictionary of concept directions."""
        nmf = NMF(dictionary)
        contribution = MeanContribution(dictionary, head)

        super().__init__(
            model=Decomposition(Layer(h), head),
            autoencoder=ConceptAutoencoder(nmf.encode, nmf.decode),
            k=len(dictionary),
            split=lambda w: w.unbind(-1),
            collect=partial(stack_concepts, like=dictionary),
            pi=nmf.probe,
            **Published(
                target="f_A",
                phi=contribution,
                rho=partial(reference_sum, reference=head.bias),
            ),
            ell=field_localizator(self.representations, mask),
        )
