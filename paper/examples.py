"""Compute numerical examples on the finite supports in the paper."""

import torch
from cxai_demos.image_review import mcd
from cxai_demos.models.vehicles import pooled_part_model
from cxai_demos.variants import ICECoverage, ICEOccurrence, LimitingDCR, SoftTCAV
from cxai_demos.vehicle_instances import vehicle_ice, vehicles

from cxai import completeness
from cxai.components import AffineProbes, Layer, Suffix
from cxai.components.detectors import MaxHead, RuleGate
from cxai.extensions.recipes import FixedScaleNorm
from cxai.methods import DCR, TCAV, PIPNet


def score_groups(inputs, scores):
    """Least-squares readouts on the empirical partition induced by the inputs."""
    labels = inputs.unique(dim=0, return_inverse=True)[1]
    groups = []
    for group in labels.unique():
        selected = labels == group
        values = scores[selected]
        mean = values.mean(dim=0)
        groups.append(
            dict(
                indices=(selected.nonzero().flatten() + 1).tolist(),
                mean=mean.tolist(),
                squared_error=float((values - mean).square().sum()),
            )
        )
    return groups


def vehicle():
    inputs = list(vehicles.dataset().values())
    ice = vehicle_ice(0, exact_rays=True)
    other = vehicle_ice(1, exact_rays=True)
    original = torch.stack(
        [torch.stack((ice.predict(x), other.predict(x))) for x in inputs]
    )
    bicycle = (original[:, 0] >= original[:, 1]).double()

    # Evaluate each exact pooled part response directly. Solver roundoff
    # in the equivalent NNLS means would split ties in the empirical partitions.
    heads = [pooled_part_model(y) for y in range(original.shape[1])]
    parts = torch.stack([heads[0].h(x) for x in inputs])
    C = parts[:, :-1]
    torch.testing.assert_close(
        C, torch.stack([ice.native_scores(x) for x in inputs]), rtol=0, atol=1e-12
    )
    c = (C >= 1).double()
    maps = torch.stack([ice.concept_localizations(x) for x in inputs])
    mask = maps[1, ..., 2]
    occurrence = ICEOccurrence.from_realization(ice).presences(inputs[1])[2]
    coverage = ICECoverage.from_realization(ice).presences(inputs[1])[2]
    torch.testing.assert_close(occurrence, mask.max())
    torch.testing.assert_close(coverage, mask.mean())

    reduced = parts.clone()
    reduced[:, -1] = 0
    reconstructed = torch.stack(
        [torch.stack([model.g(z) for model in heads]) for z in reduced]
    )
    torch.testing.assert_close(
        reconstructed[:, 0], torch.stack([ice.induced_predict(x) for x in inputs])
    )
    data = dict(
        basket=parts[:, -1].tolist(),
        pooled_logits=reconstructed.tolist(),
        logits=original.tolist(),
        decisions=bicycle.tolist(),
        C=C.tolist(),
        c=c.tolist(),
        score_groups={"C": score_groups(C, original), "c": score_groups(c, original)},
        binary=completeness(C, c, bicycle),
        occurrence_metrics=completeness(C, maps.amax((1, 2)), bicycle),
        rescaled=completeness(C, C / (1 + C), bicycle),
        coverage=completeness(C, maps.mean((1, 2)), bicycle),
        mask_sizes=maps.sum((1, 2)).int().tolist(),
        pixels=mask.numel(),
        occurrence=float(occurrence),
        mask_mean=float(coverage),
    )
    for name, method in [("ICE", ice), ("MCD", mcd())]:
        data[name] = []
        for x in inputs:
            recovered = method.recover_from_attributions(x)
            induced = method.induced_predict(x)
            torch.testing.assert_close(recovered, induced)
            data[name].append(
                dict(
                    f=float(method.predict(x)),
                    induced=float(induced),
                    recovered=float(recovered),
                    terms=method.attributions(x).tolist(),
                )
            )
    return data


def examples():
    data = {"vehicle": vehicle()}
    z = torch.tensor(
        [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=torch.double
    )
    f = (1 - z[:, 0] + z[:, 1]) / 2
    display = FixedScaleNorm(size=(1, 1), scale=0.5)
    c = torch.stack([display(v.view(1, 1, -1)).max() for v in z])
    patch = torch.tensor(
        [[[0.9, 0.2], [0.1, 0.8]], [[0.2, 0.9], [0.8, 0.1]]], dtype=torch.double
    )
    # Each input stores a row per prototype. Spatial axes precede channels.
    pipnet = PIPNet(lambda x: x.T.unsqueeze(0), MaxHead(patch.new_tensor([2.0, 1.0])))
    maxima = torch.stack([pipnet.presences(x) for x in patch])
    scores = torch.stack([pipnet.predict(x) for x in patch])

    for name, blocks, presence, prediction in (
        ("pipnet", patch, maxima, scores),
        ("mcd", z[:2], c[:2], f[:2]),
    ):
        torch.testing.assert_close(presence[0], presence[1])
        metrics = completeness(blocks, presence, prediction)
        data[name] = dict(
            C=blocks.tolist(), c=presence.tolist(), f=prediction.tolist(), **metrics
        )
    data["nonbinary"] = completeness([0, 0, 1, 1], [0] * 4, [0, 0, -1, 1])
    m = completeness(z, c, f)
    tcav = TCAV(
        Layer(lambda v: v),
        Suffix(lambda v: (1 - v[0] + v[1]) / 2),
        AffineProbes(z.new_tensor([[0.0, 1.0]]), z.new_tensor([2.0])),
    )
    soft = SoftTCAV.from_realization(tcav)
    margin = torch.stack([tcav.C_i(v, 0) for v in z])
    decisions = torch.stack([tcav.presences(v)[0] for v in z])
    confidence = torch.stack([soft.presences(v)[0] for v in z])
    data["four_states"] = {
        "MCD": m,
        "states": z.tolist(),
        "c": c.tolist(),
        "f": f.tolist(),
        "margin": margin.tolist(),
        "decisions": decisions.tolist(),
        "confidence": confidence.tolist(),
        "TCAV": completeness(margin, decisions, f),
        "sigmoid": completeness(margin, confidence, f),
    }
    w = torch.tensor([[0.8, 0.6, 0.9]], dtype=torch.double)
    rule = RuleGate(
        lambda x: torch.ones_like(x[-1]), lambda x: torch.full_like(x[-1], 0.5)
    )
    base = DCR(Layer(lambda x: x), w.shape[-1], rule)
    limiting = LimitingDCR.from_realization(base)
    a = limiting.attributions(w)
    r = limiting.relevances(w)
    torch.testing.assert_close(base.predict(w), limiting.recover_from_attributions(w))

    data["dcr"] = dict(
        gates=base.relevances(w).tolist(),
        agreement=w[0].tolist(),
        terms=a.tolist(),
        relevance=r.tolist(),
        score=float(limiting.recover_from_attributions(w)),
    )
    return data
