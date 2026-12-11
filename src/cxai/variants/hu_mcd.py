"""HUMCD at the fitted inference decomposition recorded in Appendix B."""

from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.detectors import on_support
from cxai.catalogue.dictionaries import sum_components
from cxai.catalogue.model import reference_sum
from cxai.catalogue.tokens import class_terms
from cxai.inventory import Entry, Published
from cxai.variants._parts import product

X: TypeAlias = Annotated[
    tuple[Tensor, Tensor], "RGB image and a designated segment mask"
]
Z: TypeAlias = Annotated[Tensor, "pooled masked-segment feature vector"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one ambient component vector"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (one ambient component vector)"
]


class HUMCD(Method[X, Z, Y, W]):
    def __init__(self, h, head, components):
        @realization(class_terms)
        def terms(w):
            return head.weight @ w

        @realization(on_support)
        def fields(x):
            return x[1][..., None] * terms(self.representations(x))

        ell = OnInputs(
            on_support, lambda x, i: (x[1], components.probe(h(x), i).norm())
        )
        super().__init__(
            **product(
                h,
                head,
                len(components.projectors),
                pi=components.probe,
                E=components.encode,
                D=sum_components,
                ell=Entry(ell, "published", True),
                r=Entry(
                    OnInputs.after(terms, self.representations), "published", True, "f"
                ),
                **Published(
                    target="f",
                    phi=terms,
                    ell_attr=fields,
                    rho=partial(reference_sum, reference=head.bias),
                ),
            )
        )
