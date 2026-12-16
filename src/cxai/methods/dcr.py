"""DCR at the fitted inference decomposition."""

from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.detectors import stored_presence
from cxai.catalogue.rules import rule_recovery, rule_terms
from cxai.catalogue.vector import Suffix
from cxai.methods._parts import bottleneck
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "embeddings and predicted truth degrees (m+1,k)"]
Y: TypeAlias = Annotated[Tensor, "selected class truth degree in [0,1]"]
V: TypeAlias = Annotated[Tensor, "embedding followed by truth degree"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (embedding followed by truth degree)"
]


class DCR(Realization[X, Z, Y, W]):
    def __init__(self, h, k, rule):
        self.rule = rule
        super().__init__(
            **bottleneck(
                h,
                Suffix(rule.predict),
                k,
                sigma=stored_presence,
                r=OnInputs.after(rule, self.latent),
                phi=partial(rule_terms, rule),
                rho=rule_recovery,
            )
        )
