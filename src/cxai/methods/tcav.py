"""Configured TCAV. Kim et al. (2018), https://proceedings.mlr.press/v80/kim18d.html."""

from collections.abc import Iterable
from functools import cached_property
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.catalogue.definitions import OnInputs, Parameter
from cxai.catalogue.detectors import density_sensitivity
from cxai.catalogue.fitting import fit_separators
from cxai.catalogue.model import Layer
from cxai.catalogue.spatial import stack_concepts
from cxai.catalogue.vector import (
    AffineProbes,
    Suffix,
    positive_decision,
    positive_sensitivity,
    score_gradient,
)
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "image in the feature extractor’s input layout"]
Z: TypeAlias = Annotated[Tensor, "VEC", "selected latent vector (d,)"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "R", "one signed separator distance, scalar ()"]
W: TypeAlias = Annotated[Tensor, V, "k signed separator distances (k,)"]


class TCAV(Realization[X, Z, Y, W]):
    r"""Testing with Concept Activation Vectors.

    Reference:
        https://proceedings.mlr.press/v80/kim18d.html

    Family:
        Supervised post hoc

    Description:
        TCAV uses oriented unit normals $v_i$ and normalized intercepts $b_i$.
        Presence tests $v_i^\top z+b_i>0$. Relevance tests $\nabla g(z)^\top v_i>0$.
        Averaging the latter over a class gives the cohort score. Neither test defines
        a decomposition of the logit.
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
