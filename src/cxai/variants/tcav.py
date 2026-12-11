"""Configured TCAV. Kim et al. (2018), https://proceedings.mlr.press/v80/kim18d.html."""

from collections.abc import Callable, Iterable
from functools import partial
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs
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
from cxai.inventory import Derived, Published

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "selected latent vector (d,)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one signed separator distance, scalar ()"]
W: TypeAlias = Annotated[Tensor, "k signed separator distances (k,)"]


class TCAV(Method[X, Z, Y, W]):
    """Explain a scalar logit using already fitted concept separators."""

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
            collect=partial(stack_concepts, like=normals),
            pi=self.separators.probe,
            **Published(
                target="f", r=OnInputs.after(positive_sensitivity, self.sensitivities)
            ),
            **Derived(sigma=positive_decision),
        )

    def sensitivities(self, x: X) -> Tensor:
        return self.separators.directions @ score_gradient(self.g, self.latent(x))

    def cohort_score(self, class_examples: Iterable[X]) -> Tensor:
        """Fraction of positive directional tests over examples of the selected class."""
        tests = [self.relevances(x) for x in class_examples]
        if not tests:
            raise ValueError("TCAV needs a nonempty class sample")
        return torch.stack(tests).mean(0)
