"""Runnable cases keyed by the variant identifiers in the manuscript."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from cxai.assembly import Method
from cxai.datasets import graphs, text, vehicles
from cxai_demos.graph_instances import extend_graph_gcexplainer, graph_gcexplainer
from cxai_demos.text_instances import (
    extend_text_axbench,
    extend_text_cbllm,
    text_axbench,
    text_cbllm,
)
from cxai_demos.vehicle_instances import (
    extend_vehicle_ice,
    extend_vehicle_tcav,
    vehicle_cbm,
    vehicle_crp,
    vehicle_ice,
    vehicle_tcav,
)


@dataclass(frozen=True)
class Variant:
    id: str
    name: str
    paper: str
    family: str
    domain: str
    make: Callable[[], Method]
    sample: Callable
    extend: Callable[[Method], None] | None = None

    @property
    def notebook(self):
        anchor = self.name.lower().replace(" ", "-")
        return f"../examples/{self.domain}/worked_instances.ipynb#{anchor}"


def image():
    return vehicles.dataset()["x3"]


def prefix():
    return text.dataset()["into"]


def node():
    return graphs.NodeQuery(graphs.dataset()["Marked endpoint"], 1)


VARIANTS = (
    Variant(
        "cbm-logits",
        "CBM logits",
        "https://proceedings.mlr.press/v119/koh20a.html",
        "supervised-ante",
        "vehicles",
        partial(vehicle_cbm, 0),
        image,
    ),
    Variant(
        "tcav",
        "TCAV",
        "https://proceedings.mlr.press/v80/kim18d.html",
        "supervised-post",
        "vehicles",
        partial(vehicle_tcav, 0),
        image,
        extend_vehicle_tcav,
    ),
    Variant(
        "ice",
        "ICE",
        "https://doi.org/10.1609/aaai.v35i13.17389",
        "unsupervised-post",
        "vehicles",
        partial(vehicle_ice, 0),
        image,
        extend_vehicle_ice,
    ),
    Variant(
        "crp",
        "CRP",
        "https://doi.org/10.1038/s42256-023-00711-8",
        "unsupervised-post",
        "vehicles",
        partial(vehicle_crp, 0),
        image,
    ),
    Variant(
        "cbllm-gen",
        "Generative CB-LLM",
        "https://openreview.net/forum?id=db1WNQ79wx",
        "supervised-ante",
        "text",
        text_cbllm,
        prefix,
        extend_text_cbllm,
    ),
    Variant(
        "axbench",
        "AxBench DiM",
        "https://arxiv.org/abs/2501.17148",
        "supervised-post",
        "text",
        text_axbench,
        prefix,
        extend_text_axbench,
    ),
    Variant(
        "gcexplainer",
        "GCExplainer",
        "https://arxiv.org/abs/2107.11889",
        "unsupervised-post",
        "graphs",
        graph_gcexplainer,
        node,
        extend_graph_gcexplainer,
    ),
)

# Reviewed rows awaiting a runnable configuration. Move an ID to VARIANTS when implemented.
PENDING = (
    "cbm-prob",
    "cem",
    "dcr",
    "pcbm",
    "pcbm-h",
    "lf-cbm",
    "labo",
    "graph-cbm",
    "cbllm-cls",
    "dn-cbm",
    "selective-cbm",
    "senn",
    "protopnet",
    "protopool",
    "prototree",
    "pipnet",
    "protgnn",
    "car",
    "net2vec",
    "network-dissection",
    "ibd",
    "cbm-zero",
    "ace",
    "mcd",
    "craft",
    "face",
    "conceptshap",
    "hu-mcd",
    "mlp-sae",
    "residual-sae",
    "classifsae",
    "sasa",
)
