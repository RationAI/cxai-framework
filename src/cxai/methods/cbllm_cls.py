"""ClassifierCBLLM at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.attribution import AffineTerms
from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.model import Layer, ReferenceSum
from cxai.components.positions import identity_readout
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[tuple[str, ...], Space.TEXT, "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[
    Tensor, Space.CONCEPTS, "vector of rectified sequence concept scores"
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.NONNEGATIVE, "rectified sequence concept score"]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (rectified sequence concept score)",
]


class ClassifierCBLLM(Realization[X, Z, Y, W]):
    """CB-LLM classification.

    The classifier reads rectified concept coordinates. Its signed class terms
    recover the selected logit after adding the bias.

    Family: Supervised ante hoc

    Citation: <https://proceedings.iclr.cc/paper_files/paper/2025/hash/de4ce91dfe56b919ee1c228d6a78f866-Abstract-Conference.html>
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
    phi = AffineTerms(g, D)
    rho = ReferenceSum(g.bias)
    r_native = Compose(phi, h)
