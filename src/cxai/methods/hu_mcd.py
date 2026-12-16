"""HUMCD at the fitted inference decomposition."""

from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.detectors import component_terms, on_support
from cxai.catalogue.dictionaries import sum_components
from cxai.catalogue.model import reference_sum
from cxai.methods._parts import product
from cxai.realization import Realization

X: TypeAlias = Annotated[
    tuple[Tensor, Tensor], "RGB image and a designated segment mask"
]
Z: TypeAlias = Annotated[Tensor, "pooled masked-segment feature vector"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one ambient component vector"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (one ambient component vector)"
]


class HUMCD(Realization[X, Z, Y, W]):
    def __init__(self, h, head, components):
        terms = partial(component_terms, weight=head.weight)

        @realization(on_support)
        def fields(x):
            return x[1][..., None] * terms(self.representations(x))

        ell = OnInputs(
            on_support, lambda x, i: (x[1], self.representations(x)[..., i].norm())
        )
        super().__init__(
            **product(
                h,
                head,
                components.k,
                pi=components.probe,
                E=components.encode,
                D=sum_components,
                native_localization=ell,
                native_relevance=OnInputs.after(terms, self.representations),
                phi=terms,
                ell_attr=fields,
                rho=partial(reference_sum, reference=head.bias),
            )
        )
