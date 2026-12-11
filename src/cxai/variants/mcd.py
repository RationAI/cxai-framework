"""MCD at the fitted inference decomposition recorded in Appendix B."""

from functools import partial
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.detectors import component_means, concept_cam, norm_map, resize
from cxai.catalogue.dictionaries import sum_components
from cxai.catalogue.model import reference_sum
from cxai.inventory import Entry, Published
from cxai.variants._parts import product

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "spatial feature tensor"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "field of ambient component vectors"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (field of ambient component vectors)"
]


class MCD(Method[X, Z, Y, W]):
    def __init__(self, h, head, components):
        k = len(components.projectors)
        phi = partial(component_means, weight=head.weight)

        @realization(norm_map)
        def ell(x, i):
            z = h(x)
            maximum = z.norm(dim=-1).max()
            v = components.probe(z, i).norm(dim=-1)
            return resize(v / torch.where(maximum > 0, maximum, 1), x.shape[:2])

        @realization(concept_cam)
        def maps(x):
            fields = torch.einsum("...dk,d->...k", components.encode(h(x)), head.weight)
            return torch.stack(
                [concept_cam(v, x.shape[:2]) for v in fields.unbind(-1)], -1
            )

        super().__init__(
            **product(
                h,
                head,
                k,
                pi=components.probe,
                E=components.encode,
                D=sum_components,
                ell=Entry(ell, "published", True),
                r=Entry(
                    OnInputs.after(phi, self.representations), "published", True, "f"
                ),
                **Published(
                    target="f",
                    phi=phi,
                    ell_attr=maps,
                    rho=partial(reference_sum, reference=head.bias),
                ),
            )
        )
