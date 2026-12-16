"""CAR at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.detectors import density_sensitivity
from cxai.catalogue.rules import detector_ig
from cxai.catalogue.vector import Suffix, positive_decision, score_gradient
from cxai.methods._parts import product
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "whole-image latent vector"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "signed kernel decision score"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (signed kernel decision score)"
]


class CAR(Realization[X, Z, Y, W]):
    def __init__(self, h, head, probe, positive, negative):
        def density(z, i):
            return (
                probe.kernel(z, positive[i]).mean()
                - probe.kernel(z, negative[i]).mean()
            )

        self.density = density

        def gradients(x):
            z = h(x)
            return score_gradient(head, z), torch.stack(
                [
                    score_gradient(lambda v: density(v, i), z)
                    for i in range(len(positive))
                ]
            )

        super().__init__(
            **product(
                h,
                Suffix(head),
                len(positive),
                pi=probe.probe,
                sigma=positive_decision,
                native_localization=realization(detector_ig)(
                    lambda x, i: self.detector_map(x, i, torch.zeros_like(x)).sum(-1)
                ),
                native_relevance=OnInputs(density_sensitivity, gradients),
            )
        )

    def detector_map(self, x, i, reference):
        """Explain change in concept density relative to the reference image."""
        return detector_ig(lambda v: self.density(self.h(v), i), x, reference)
