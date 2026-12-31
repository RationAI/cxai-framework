"""AxBench difference-in-means sequence detection, https://arxiv.org/abs/2501.17148."""

from collections.abc import Callable
from functools import partial

from cxai.components.channels import identity
from cxai.components.definitions import Parameter
from cxai.components.localization import Aggregate, BlockDisplay
from cxai.components.model import Layer
from cxai.components.spatial import spatial_max
from cxai.components.vector import AffineProbes, Suffix
from cxai.framework import Method
from cxai.spaces import Field, Space


class AxBenchDiM(Method):
    """AxBench DiM.

    Project each token state on the normalized difference between positive and
    comparison means. The maximum over tokens is a native score.

    Family: Supervised post hoc

    Citation: <https://arxiv.org/abs/2501.17148>
    """

    X = Space.TEXT
    Y = Space.LOGIT
    Z = Field(Space.VECTOR)
    Vi = Field(Space.REAL)

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    probes = Parameter(AffineProbes)
    h = Layer(extractor)
    g = Suffix(head)
    k = probes.k
    pi = probes.probe

    def __init__(self, extractor: Callable, head: Callable, probes: AffineProbes):
        super().__init__(extractor=extractor, head=head, probes=probes)

    @classmethod
    def from_means(cls, extractor, head, positive, comparison):
        """Use one difference of means per concept, with zero intercepts."""
        if positive.shape != comparison.shape or positive.ndim != 2:
            raise ValueError("expected matching concept × feature mean matrices")
        probes = AffineProbes(positive - comparison, positive.new_zeros(len(positive)))
        return cls(extractor, head, probes)

    alpha_native = partial(spatial_max, dim=0)
    sigma_native = Aggregate(alpha_native)
    ell_native = BlockDisplay(identity)
