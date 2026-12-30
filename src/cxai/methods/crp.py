"""Single-layer channel conditions of Concept Relevance Propagation (Achtibat et al., 2023)."""

from collections.abc import Callable
from numbers import Real
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import (
    ChannelAttribution,
    ChannelMap,
    conditioned_maps,
    identity,
    signed_field,
)
from cxai.components.definitions import Compose, OnInputs, Parameter
from cxai.components.localization import Aggregate
from cxai.components.model import Layer, ReferenceSum
from cxai.components.spatial import spatial_sum
from cxai.components.vector import Suffix
from cxai.framework import Realization
from cxai.spaces import Field, Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[
    Tensor, Space.CONCEPTS, "selected layer with k channels (H, W, k)"
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Field(Space.REAL), "one channel field (H, W)"]
W: TypeAlias = Annotated[Tensor, V, "all channel fields (H, W, k)"]


class CRP(Realization[X, Z, Y, W]):
    """CRP.

    Condition propagation on each channel. The layer rule propagates the selected
    score and the input rule propagates one channel’s seed to RGB. Recovery
    requires conservation up to the reference offset.

    Family: Unsupervised post hoc

    Citation: <https://doi.org/10.1038/s42256-023-00711-8>
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    channels = Parameter(int)
    to_layer = Parameter(Callable)
    to_input = Parameter(Callable)
    reference = Parameter(Real, default=0.0)
    h = Layer(extractor)
    g = Suffix(head)

    def k(self):
        return self.channels

    E = D = identity

    alpha_native = spatial_sum
    sigma_native = Aggregate(alpha_native)
    ell_native = ChannelMap(h, to_input)
    phi = ChannelAttribution(to_layer)
    rho = ReferenceSum(reference)
    r_native = Compose(phi, h)
    ell_attr = OnInputs(
        signed_field,
        lambda self, x: (
            conditioned_maps(x, self.to_layer(self.latent(x)), self.to_input),
        ),
    )
    alpha_attr = spatial_sum
