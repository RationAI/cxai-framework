"""CBMZero at the fitted inference decomposition recorded in Appendix B."""

from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.channels import AffineHead
from cxai.catalogue.model import reference_sum
from cxai.catalogue.tokens import class_terms
from cxai.inventory import Published
from cxai.variants._parts import product

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "original feature vector"]
Y: TypeAlias = Annotated[Tensor, "selected logit minus mean logit"]
V: TypeAlias = Annotated[Tensor, "one affine concept coordinate"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (one affine concept coordinate)"
]


class CBMZero(Method[X, Z, Y, W]):
    def __init__(self, h, encoder, class_weights, class_bias, y):
        direction = class_weights[y] - class_weights.mean(0)
        intercept = class_bias[y] - class_bias.mean()
        head = AffineHead(direction, intercept)
        weights = encoder.inverse @ direction
        offset = intercept - encoder.bias @ weights
        super().__init__(
            **product(
                h,
                head,
                len(weights),
                pi=encoder.probe,
                E=encoder.encode,
                D=encoder.decode,
                **Published(
                    target="f",
                    phi=partial(class_terms, weights=weights),
                    rho=partial(reference_sum, reference=offset),
                ),
            )
        )
