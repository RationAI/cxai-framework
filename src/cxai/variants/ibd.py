"""IBD at the fitted inference decomposition recorded in Appendix B."""

from functools import partial
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.detectors import concept_cam
from cxai.catalogue.tokens import class_terms
from cxai.inventory import Derived, Published
from cxai.variants._parts import product

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "spatial feature tensor"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "directional response field"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (directional response field)"
]


class IBD(Method[X, Z, Y, W]):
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
                **Derived(pi=directions.probe),
                **Published(target="f", phi=phi, ell_attr=maps),
            )
        )
