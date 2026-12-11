"""DCR at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.detectors import stored_presence
from cxai.catalogue.vector import Suffix
from cxai.inventory import Published
from cxai.variants._parts import bottleneck

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "embeddings and predicted truth degrees (m+1,k)"]
Y: TypeAlias = Annotated[Tensor, "selected class truth degree in [0,1]"]
V: TypeAlias = Annotated[Tensor, "embedding followed by truth degree"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (embedding followed by truth degree)"
]


class DCR(Method[X, Z, Y, W]):
    def __init__(self, h, k, rule):
        self.rule = rule
        super().__init__(
            **bottleneck(
                h,
                Suffix(lambda w: rule.literals(w).min()),
                k,
                sigma=stored_presence,
                **Published(target="f", r=OnInputs.after(rule, h)),
            )
        )
