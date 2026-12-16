"""Configured TCAV. Kim et al. (2018), https://proceedings.mlr.press/v80/kim18d.html."""

from collections.abc import Callable, Iterable
from functools import partial
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.catalogue.definitions import OnInputs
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
from cxai.framework import Decomposition
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "image in the feature extractor’s input layout"]
Z: TypeAlias = Annotated[Tensor, "selected latent vector (d,)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one signed separator distance, scalar ()"]
W: TypeAlias = Annotated[Tensor, "k signed separator distances (k,)"]


class TCAV(Realization[X, Z, Y, W]):
    """Explain a scalar logit using already fitted concept separators."""

    @classmethod
    def fit(cls, model, inputs, labels):
        """Fit one bank of oriented separators, one binary label column per concept."""
        with torch.no_grad():
            states = [model.h(x) for x in inputs]
        if not states or any(z.shape != states[0].shape for z in states):
            raise ValueError("TCAV needs nonempty, equal-shaped fitting states")
        shape = states[0].shape
        bank = fit_separators(states, labels)

        def h(x):
            z = model.h(x)
            if z.shape != shape:
                raise ValueError("TCAV input has a different latent shape")
            return z.flatten()

        return cls(
            h,
            lambda z: model.g(z.reshape(shape)),
            normals=bank.directions,
            intercepts=bank.offsets,
        )

    def __init__(
        self,
        h: Callable[[X], Z],
        head: Callable[[Z], Y],
        *,
        normals: Tensor,
        intercepts: Tensor,
    ):
        self.separators = AffineProbes(normals, intercepts)
        super().__init__(
            model=Decomposition(Layer(h), Suffix(head)),
            k=len(normals),
            native_relevance=OnInputs(
                density_sensitivity,
                lambda x: (
                    score_gradient(head, self.latent(x)),
                    self.separators.directions,
                ),
            ),
            collect=partial(stack_concepts, like=normals),
            pi=self.separators.probe,
            r=OnInputs.after(positive_sensitivity, self.sensitivities),
            sigma=positive_decision,
        )

    def sensitivities(self, x: X) -> Tensor:
        return self.separators.directions @ score_gradient(self.g, self.latent(x))

    def cohort_score(self, class_examples: Iterable[X]) -> Tensor:
        """Fraction of positive directional tests over examples of the selected class."""
        tests = [self.relevances(x) for x in class_examples]
        if not tests:
            raise ValueError("TCAV needs a nonempty class sample")
        return torch.stack(tests).mean(0)
