"""IBD at the fitted inference decomposition."""

from functools import partial
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.detectors import concept_cam, relative_display, resize
from cxai.catalogue.tokens import class_terms
from cxai.methods._parts import product, term_importance
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "spatial feature tensor"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "directional response field"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (directional response field)"
]


class IBD(Realization[X, Z, Y, W]):
    def __init__(self, h, head, directions, coefficients):
        self.bank = directions
        self.weights = coefficients
        phi = OnInputs(
            partial(class_terms, weights=coefficients), lambda w: (w.mean((0, 1)),)
        )

        @realization(concept_cam)
        def maps(x):
            fields = directions(h(x)) * coefficients
            return torch.stack(
                [concept_cam(v, x.shape[:2]) for v in fields.unbind(-1)], -1
            )

        super().__init__(
            **product(
                h,
                head,
                len(coefficients),
                pi=directions.probe,
                native_relevance=term_importance(self.representations, phi),
                native_localization=realization(relative_display)(
                    lambda x, i: resize(self.representations(x)[..., i], x.shape[:2])
                ),
                phi=phi,
                ell_attr=maps,
            )
        )
