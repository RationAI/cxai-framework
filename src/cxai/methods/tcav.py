"""Configured TCAV. Kim et al. (2018), https://proceedings.mlr.press/v80/kim18d.html."""

from collections.abc import Iterable
from functools import cached_property
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.components.definitions import OnInputs, Parameter
from cxai.components.detectors import density_sensitivity
from cxai.components.fitting import fit_separators
from cxai.components.model import Layer
from cxai.components.spatial import stack_concepts
from cxai.components.vector import (
    AffineProbes,
    Suffix,
    positive_decision,
    positive_sensitivity,
    score_gradient,
)
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[
    Tensor, Space.IMAGE, "image in the feature extractor’s input layout"
]
Z: TypeAlias = Annotated[Tensor, Space.VECTOR, "selected latent vector (d,)"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.REAL, "one signed separator distance, scalar ()"]
W: TypeAlias = Annotated[Tensor, V, "k signed separator distances (k,)"]


class TCAV(Realization[X, Z, Y, W]):
    """TCAV.

    TCAV uses oriented unit normals and normalized intercepts.
    Presence tests for a positive margin. Relevance tests whether the directional
    derivative of the score along the normal is positive.
    Averaging the latter over a class gives the cohort score. Neither test defines
    a decomposition of the logit.

    Family: Supervised post hoc

    Citation: <https://proceedings.mlr.press/v80/kim18d.html>
    """

    h = Parameter(Layer)
    g = Parameter(Suffix)
    separators = Parameter(AffineProbes)

    k = separators.k
    pi = separators.probe
    collect = stack_concepts
    sigma = positive_decision
    r_native = OnInputs(
        density_sensitivity,
        lambda self, x: (
            score_gradient(self.g, self.latent(x)),
            self.separators.directions,
        ),
    )
    r = OnInputs(positive_sensitivity, lambda self, x: (self.sensitivities(x),))

    @cached_property
    def state_shape(self):
        return (self.separators.directions.shape[1],)

    @classmethod
    def fit(cls, model, inputs, labels):
        """Fit one bank of oriented separators, one binary label column per concept."""
        with torch.no_grad():
            states = [model.h(x) for x in inputs]
        if not states or any(z.shape != states[0].shape for z in states):
            raise ValueError("TCAV needs nonempty, equal-shaped fitting states")
        shape = states[0].shape
        bank = fit_separators(states, labels)

        return cls.from_separators(model, bank, shape)

    @classmethod
    def from_separators(cls, model, bank, shape):
        """Attach fitted separators to the same latent layout and selected output."""

        def h(x):
            z = model.h(x)
            if z.shape != shape:
                raise ValueError("TCAV input has a different latent shape")
            return z.flatten()

        result = cls(
            Layer(h),
            Suffix(lambda z: model.g(z.reshape(shape))),
            bank,
        )
        result.state_shape = tuple(shape)
        return result

    def sensitivities(self, x: X) -> Tensor:
        return self.separators.directions @ score_gradient(self.g, self.latent(x))

    def cohort_score(self, class_examples: Iterable[X]) -> Tensor:
        """Fraction of positive directional tests over examples of the selected class."""
        tests = [self.relevances(x) for x in class_examples]
        if not tests:
            raise ValueError("TCAV needs a nonempty class sample")
        return torch.stack(tests).mean(0)
