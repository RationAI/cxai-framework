"""Explain a visual reasoner by intervening at its object slots."""

from functools import partial

import torch

from cxai import Realization
from cxai.components.model import reference_sum
from cxai.components.rules import shapley
from cxai.framework import Decomposition


def object_method(reasoner):
    """Treat each object vector as one block. The all-empty input is the reference."""

    def detect(image):
        return reasoner.pm(image[None])[0].T

    def score(w):
        facts = reasoner.fc(w.T[None], reasoner.atoms, reasoner.bk)
        return reasoner.predict(reasoner.im(facts), "kp")[0]

    empty = torch.zeros(reasoner.pm.d, reasoner.pm.e)
    return Realization(
        model=Decomposition(detect, score),
        k=reasoner.pm.e,
        E=lambda z: z,
        D=lambda w: w,
        split=lambda w: w.unbind(-1),
        collect=lambda xs: torch.stack(xs, -1),
        phi=partial(shapley, score, reference=empty),
        rho=partial(reference_sum, reference=score(empty)),
    )


def analyze(method, image):
    """Evaluate every subset separately. The published soft OR can couple batch elements."""
    z = method.representations(image)
    n = z.shape[1]
    scores = []
    for mask in range(1 << n):
        keep = torch.tensor([bool(mask & (1 << i)) for i in range(n)])
        scores.append(float(method.g(z * keep)))
    phi = method.attributions(image)
    torch.testing.assert_close(method.rho(phi), method.predict(image))
    return z.T, phi, scores


def minimal_groups(scores, threshold):
    """Inclusion-minimal sets that cross the threshold. No monotonicity assumed."""
    winners = []
    for mask, s in enumerate(scores):
        if s > threshold and not any(mask & m == m for m in winners):
            winners.append(mask)
    return winners
