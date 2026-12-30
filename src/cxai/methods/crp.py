"""Single-layer channel conditions of Concept Relevance Propagation (Achtibat et al., 2023)."""

from collections.abc import Callable
from numbers import Real
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import (
    ChannelAttribution,
    conditioned_maps,
    identity,
    signed_field,
)
from cxai.catalogue.definitions import Compose, OnInputs, Parameter, realization
from cxai.catalogue.model import Layer, ReferenceSum
from cxai.catalogue.spatial import spatial_sum
from cxai.catalogue.vector import Suffix
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "selected layer with k channels (H, W, k)"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "RG", "one channel field (H, W)"]
W: TypeAlias = Annotated[Tensor, V, "all channel fields (H, W, k)"]


class CRP(Realization[X, Z, Y, W]):
    """CRP.

    Reference:
        https://doi.org/10.1038/s42256-023-00711-8

    Family:
        Unsupervised post hoc

    Description:
        Condition propagation on each channel. The layer rule propagates the selected
        score and the input rule propagates one channel’s seed to RGB. Recovery
        requires conservation up to the reference offset.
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

    @realization(spatial_sum)
    def sigma_native(self, v, i):
        return v.sum()

    @realization(signed_field)
    def ell_native(self, x, i):
        layer = self.latent(x)
        seed = layer.new_zeros(layer.shape)
        seed[..., i] = layer[..., i]
        return self.to_input(x, seed).sum(-1)

    alpha_native = spatial_sum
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
