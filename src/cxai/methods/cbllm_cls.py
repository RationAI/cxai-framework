"""ClassifierCBLLM at the fitted inference decomposition."""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import AffineHead, identity
from cxai.catalogue.definitions import Compose, Parameter
from cxai.catalogue.model import Layer, ReferenceSum
from cxai.catalogue.positions import identity_readout
from cxai.catalogue.tokens import class_terms
from cxai.framework import Realization

X: TypeAlias = Annotated[tuple[str, ...], "TXT", "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[Tensor, "W", "vector of rectified sequence concept scores"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "N", "rectified sequence concept score"]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (rectified sequence concept score)",
]


class ClassifierCBLLM(Realization[X, Z, Y, W]):
    """CB-LLM classification.

    Reference:
        https://proceedings.iclr.cc/paper_files/paper/2025/hash/de4ce91dfe56b919ee1c228d6a78f866-Abstract-Conference.html

    Family:
        Supervised ante hoc

    Description:
        The classifier reads rectified concept coordinates. Its signed class terms
        recover the selected logit after adding the bias.
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
    phi = partial(class_terms, weights=g.weight)
    rho = ReferenceSum(g.bias)
    r_native = Compose(phi, h)
