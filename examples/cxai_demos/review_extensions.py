"""Example configurations. All calibration states and reference choices are explicit."""

import torch

from cxai.catalogue.channels import sigmoid
from cxai.catalogue.definitions import realization
from cxai.catalogue.rules import saturate
from cxai.catalogue.spatial import RegionReplacement
from cxai.catalogue.vector import positive_decision
from cxai.explanation import UndefinedLocalization
from cxai_demos.datasets import text, vehicles
from cxai_demos.datasets.graphs import Graph
from cxai.extensions.ante_hoc import (
    extend_mean_head,
    extend_prototypes,
    extend_replacement,
    extend_sequence_classifier,
)
from cxai.extensions.post_hoc import (
    extend_crop_dictionary,
    extend_segments,
    extend_spatial_dictionary,
    extend_spatial_probes,
    extend_token_dictionary,
    extend_vector_probe,
)
from cxai_demos.models.text import token_states

from . import image_review as im
from .vehicle_instances import vehicle_regions


@realization(RegionReplacement)
class NodeReplacement:
    """Replace one node's messages by isolating it and clearing its marker."""

    def __call__(self, x, score, target, *, absolute):
        before = score(x)
        changes = []
        for i in range(len(x.markers)):
            markers = tuple(0 if i == j else m for j, m in enumerate(x.markers))
            masked = Graph(markers, tuple(edge for edge in x.edges if i not in edge))
            delta = before - score(masked)
            changes.append(delta.abs() if absolute else delta.clamp_min(0))
        weights = torch.stack(changes)
        mass = weights.sum(0)
        if ((mass == 0) & (target != 0)).any():
            raise UndefinedLocalization(
                "nonzero target has no node replacement response"
            )
        return weights * (target / torch.where(mass > 0, mass, 1))

    def concept(self, x, score, target):
        return self(x, score, target, absolute=False).squeeze(-1)


@realization(sigmoid)
def response_sigmoid(v, i):
    return v[0].sigmoid()


def extended(id, method, *, output=0, reference_length=None):
    """Select the configuration for the reviewed decomposition by manuscript identifier."""
    size = vehicles.IMAGE_SIZE
    if id in ("cbm-prob", "cem", "dcr", "pcbm", "pcbm-h", "lf-cbm"):
        cell_logits = {
            "cbm-prob": im.field,
            "cem": lambda x: im.field(x) * (1 + 0.3 * 0.5 + 0.15 - 0.02),
            "dcr": im.truth_logits,
            "pcbm": im.concept_fields,
            "pcbm-h": im.concept_fields,
            "lf-cbm": lambda x: ((im.field(x) @ im.DIRECTIONS.T) - 0.1) / 0.5,
        }[id]
        return extend_mean_head(
            method,
            cell_logits,
            # Every cell covers equally many pixels for these vehicle detectors.
            grid=None,
            hybrid=id == "pcbm-h",
            embedding=id == "cem",
            logic=id == "dcr",
            example_representation=method.h(vehicles.dataset()["x1"])
            if id == "cem"
            else None,
        )
    if id in (
        "senn",
        "selective-cbm",
        "dn-cbm",
        "cbm-zero",
        "labo",
        "graph-cbm",
        "protgnn",
    ):
        graph = id in ("graph-cbm", "protgnn")
        return extend_replacement(
            method,
            NodeReplacement() if graph else vehicle_regions(),
            activation={
                "dn-cbm": saturate,
                "senn": response_sigmoid,
                "selective-cbm": positive_decision,
            }.get(id, sigmoid),
            detector_scores=im.similarities if id == "selective-cbm" else None,
            coefficient_pair=id == "senn",
            structural=id == "graph-cbm",
            dims=(0,) if graph else (0, 1),
        )
    if id == "cbllm-cls":
        return extend_sequence_classifier(
            method, lambda x: token_states(x)[:, :2].relu()
        )
    if id in ("protopnet", "protopool", "pipnet", "prototree"):
        return extend_prototypes(
            method,
            focal=id == "protopool",
            tree_fields=method.patch_probabilities if id == "prototree" else None,
            example_representation=method.h(vehicles.dataset()["x1"])
            if id == "prototree"
            else None,
        )
    if id in ("ace", "car", "net2vec", "network-dissection", "ibd"):
        states = torch.cat(
            [im.field(x).reshape(-1, 3) for x in vehicles.dataset().values()]
        )
        if id in ("ace", "car"):
            samples = list(vehicles.dataset().values())
            blank = torch.zeros_like(samples[0])
            primaries = torch.eye(3, dtype=blank.dtype)
            calibration = torch.stack(
                [
                    method.h(x)
                    for x in [*samples, blank, *(blank + c for c in primaries)]
                ]
            )
            return extend_vector_probe(method, calibration, vehicle_regions())
        example = method.representations(vehicles.dataset()["x1"])
        return extend_spatial_probes(
            method,
            states,
            size,
            example_representation=example,
            directional=id == "ibd",
        )
    if id in ("mcd", "face", "conceptshap", "crp"):
        reference = None
        if id == "face":
            reference = method.E(method.features(vehicles.dataset()["x1"]))
        elif id == "conceptshap":
            reference = method.representations(vehicles.dataset()["x1"])
        return extend_spatial_dictionary(
            method, kind=id, size=size, output=output, example_representation=reference
        )
    if id == "hu-mcd":
        return extend_segments(method)
    if id == "craft":
        return extend_crop_dictionary(
            method,
            example_representation=method.representations(vehicles.dataset()["x1"]),
        )
    if id in ("sasa", "mlp-sae", "classifsae", "residual-sae"):
        auxiliary = None
        selected = None
        validate = None
        if id == "classifsae":
            length = (
                reference_length
                if reference_length is not None
                else len(text.dataset()["into"])
            )

            def validate(x):
                if len(x) != length:
                    raise ValueError(
                        f"the selected reference expects a sequence of length {length}"
                    )

            def auxiliary(w):
                return w.new_zeros(length - 1, method.dictionary.atoms.shape[-1])

            def selected(x):
                return method.dictionary.encode(token_states(x)[-1])

        if id == "mlp-sae":

            def auxiliary(w):
                return w.new_zeros(len(w), method.dictionary.atoms.shape[-1])

        return extend_token_dictionary(
            method,
            example_representation=method.representations(text.dataset()["into"]),
            # Layer normalization makes the MLP gradient steep near the zero reference.
            steps=64 if id == "mlp-sae" else 16,
            auxiliary=auxiliary,
            selected_prefix=selected,
            groups=id == "sasa",
            validate_input=validate,
        )
    raise KeyError(id)
