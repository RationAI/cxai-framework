"""Single-layer channel conditions of Concept Relevance Propagation (Achtibat et al., 2023)."""

from collections.abc import Callable
from numbers import Real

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
from cxai.framework import Method
from cxai.spaces import Field, Space


class CRP(Method):
    """CRP.

    Condition propagation on each channel. The layer rule propagates the selected
    score and the input rule propagates one channel’s seed to RGB. Recovery
    requires conservation up to the reference offset.

    Family: Unsupervised post hoc

    Citation: <https://doi.org/10.1038/s42256-023-00711-8>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Space.CONCEPTS
    Vi = Field(Space.REAL)

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    channels = Parameter(int)
    to_layer = Parameter(Callable)
    to_input = Parameter(Callable)
    reference = Parameter(Real)
    h = Layer(extractor)
    g = Suffix(head)

    def __init__(
        self,
        extractor: Callable,
        head: Callable,
        channels: int,
        to_layer: Callable,
        to_input: Callable,
        reference: Real = 0.0,
    ):
        super().__init__(
            extractor=extractor,
            head=head,
            channels=channels,
            to_layer=to_layer,
            to_input=to_input,
            reference=reference,
        )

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
