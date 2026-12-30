"""Numerical appendix example and its empirical errors on the four vehicle images."""

import torch
from torch import Tensor

from cxai.components.empirical import disagreement, optimal_predictions, rmse
from cxai.components.spatial import allocate_relevance
from cxai_demos.models.vehicles import part_field
from cxai.framework import Decomposition, Realization


def latent(x: Tensor) -> Tensor:
    return part_field(x).amax(dim=(0, 1)) * x.new_tensor([1, 2, 0.5, 1])


def scores(z: Tensor) -> Tensor:
    wheels, _, helmet, basket = z.unbind()
    return torch.stack((3 * wheels + 2 * basket, wheels + 6 * helmet))


FIGURE_MODEL = Decomposition(latent, scores)


def figure_phi(w: Tensor) -> Tensor:
    return w[:, None] * w.new_tensor([[3, 1], [0, 0], [0, 6]])


def motorcycle_relevance(a: Tensor) -> Tensor:
    weights = a[:, 1].abs()
    return weights / weights.sum() if weights.sum() > 0 else torch.zeros_like(weights)


FIGURE = Realization(
    model=FIGURE_MODEL,
    k=3,
    E=lambda z: z[:3],
    D=lambda w: torch.cat((w, w.new_zeros(1))),
    phi=figure_phi,
    rho=lambda terms: terms.sum(dim=0),
    tau=motorcycle_relevance,
)


def figure_explanation(x: Tensor) -> dict[str, Tensor]:
    z = FIGURE_MODEL.h(x)
    w = FIGURE.E(z)
    decoded = FIGURE.D(w)
    a = FIGURE.phi(w)
    r = FIGURE.tau(a)
    support = part_field(x)[..., :3]
    counts = support.sum(dim=(0, 1))
    shares = support / counts.clamp(min=1)
    return dict(
        z=z,
        reconstructed=decoded,
        F=FIGURE_MODEL.g(z),
        F_A=scores(decoded),
        C=w,
        c=(w >= 1).to(w.dtype),
        phi=a,
        recovered=FIGURE.rho(a),
        r=r,
        concept_maps=support * w.clamp(max=1),
        attribution_maps=shares[..., None] * a,
        relevance_maps=allocate_relevance(shares, r),
    )


def figure_errors(rows: list[dict[str, Tensor]]) -> dict[str, float]:
    data = {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
    scores, induced = data["F"], data["F_A"]
    labels = scores.argmax(dim=1)
    errors = dict(
        RE=rmse(data["z"], data["reconstructed"]),
        FE_F=rmse(scores, induced),
        FE_f=disagreement(labels, induced.argmax(dim=1)),
    )
    for code, key in (("RCE", "C"), ("PCE", "c")):
        best = optimal_predictions(data[key], scores, lambda v: v.mean(dim=0))
        majority = optimal_predictions(
            data[key], labels, lambda v: v.bincount().argmax()
        )
        errors[code + "_F"] = rmse(scores, best)
        errors[code + "_f"] = disagreement(labels, majority)
    recovered = data["recovered"]
    errors["ARE_F"] = rmse(scores, recovered)
    errors["ARE_f"] = disagreement(labels, recovered.argmax(dim=1))
    errors["ARE_F_A"] = rmse(induced, recovered)
    errors["ARE_f_A"] = disagreement(induced.argmax(dim=1), recovered.argmax(dim=1))
    return errors
