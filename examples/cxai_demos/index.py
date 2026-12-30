"""Runnable cases keyed by the variant identifiers in the manuscript."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

from cxai.framework import Realization
from cxai.review.specifications import specification
from cxai_demos import graph_review, image_review, sequence_review
from cxai_demos.datasets import graphs, text, vehicles
from cxai_demos.graph_instances import extend_graph_gcexplainer, graph_gcexplainer
from cxai_demos.review_extensions import extended
from cxai_demos.text_instances import (
    extend_text_axbench,
    extend_text_cbllm,
    text_axbench,
    text_cbllm,
)
from cxai_demos.vehicle_instances import (
    extend_vehicle_cbm,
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
    domain: str
    make: Callable[[], Realization]
    sample: Callable
    extend: Callable[[Realization], Realization] | None = None
    image_class: str | None = None
    text_target: str | None = None

    @property
    def paper(self):
        return specification(self.id).source

    @property
    def family(self):
        return {
            "AS": "supervised-ante",
            "AU": "unsupervised-ante",
            "PS": "supervised-post",
            "PU": "unsupervised-post",
        }[specification(self.id).family]

    def for_image_class(self, name: str):
        if self.domain != "vehicles":
            raise ValueError(f"{self.name} uses {self.domain} inputs")
        if name not in vehicles.CLASSES:
            raise ValueError(f"choose an image class from {vehicles.CLASSES}")
        y = vehicles.CLASSES.index(name)
        if self.id == "face":
            # FACE predicts a distribution. Only the extension explains one coordinate.
            return replace(
                self, extend=partial(extended, self.id, output=y), image_class=name
            )
        return replace(self, make=partial(self.make, y=y), image_class=name)

    def for_text(self, target: str, prefix_key: str = "into", *, tokens=None):
        if self.domain != "text":
            raise ValueError(f"{self.name} uses {self.domain} inputs")
        if target not in text.TARGETS:
            raise ValueError(f"choose a text target from {text.TARGETS}")
        if tokens is None:
            prefixes = text.dataset()
            if prefix_key not in prefixes:
                raise ValueError(f"choose a prefix from {tuple(prefixes)}")
            tokens = prefixes[prefix_key]
        extension = self.extend
        if self.id == "classifsae":
            extension = partial(extended, self.id, reference_length=len(tokens))
        return replace(
            self,
            make=partial(self.make, target=target),
            sample=lambda: tokens,
            extend=extension,
            text_target=target,
        )

    @property
    def reference_link(self):
        factory = self.make.func if isinstance(self.make, partial) else self.make
        if factory.__module__ in (
            image_review.__name__,
            sequence_review.__name__,
            graph_review.__name__,
        ):
            return f"../src/cxai/methods/{self.id.replace('-', '_')}.py"
        anchor = self.name.lower().replace(" ", "-")
        return f"../examples/{self.domain}/worked_instances.ipynb#{anchor}"


def image():
    return vehicles.dataset()["x3"]


def prefix(key="into"):
    return text.dataset()[key]


def node():
    return graphs.NodeQuery(graphs.dataset()["Marked endpoint"], 1)


VARIANTS = (
    Variant(
        "cbm-logits",
        "CBM logits",
        "vehicles",
        partial(vehicle_cbm, y=0),
        image,
        extend_vehicle_cbm,
    ),
    Variant(
        "tcav",
        "TCAV",
        "vehicles",
        partial(vehicle_tcav, y=0),
        image,
        extend_vehicle_tcav,
    ),
    Variant(
        "ice", "ICE", "vehicles", partial(vehicle_ice, y=0), image, extend_vehicle_ice
    ),
    Variant(
        "crp",
        "CRP",
        "vehicles",
        partial(vehicle_crp, y=0),
        image,
    ),
    Variant(
        "cbllm-gen",
        "Generative CB-LLM",
        "text",
        text_cbllm,
        prefix,
        extend_text_cbllm,
    ),
    Variant(
        "axbench",
        "AxBench DiM",
        "text",
        text_axbench,
        prefix,
        extend_text_axbench,
    ),
    Variant(
        "gcexplainer",
        "GCExplainer",
        "graphs",
        graph_gcexplainer,
        node,
        extend_graph_gcexplainer,
    ),
)


def graph():
    return graphs.dataset()["Marked endpoint"]


def masked_image(x=None):
    if x is None:
        x = image()
    mask = x.new_zeros(x.shape[:2])
    mask[:, : x.shape[1] // 2] = 1
    return x, mask


VARIANTS += (
    Variant(
        "cbm-prob",
        "CBM (prob.)",
        "vehicles",
        image_review.cbm_prob,
        image,
    ),
    Variant(
        "cem",
        "CEM",
        "vehicles",
        image_review.cem,
        image,
    ),
    Variant("dcr", "DCR", "vehicles", image_review.dcr, image),
    Variant(
        "pcbm",
        "PCBM",
        "vehicles",
        image_review.pcbm,
        image,
    ),
    Variant(
        "pcbm-h",
        "PCBM-h",
        "vehicles",
        image_review.pcbm_h,
        image,
    ),
    Variant(
        "lf-cbm",
        "LF-CBM",
        "vehicles",
        image_review.lf_cbm,
        image,
    ),
    Variant(
        "labo",
        "LaBo",
        "vehicles",
        image_review.labo,
        image,
    ),
    Variant(
        "graph-cbm",
        "Graph CBM",
        "graphs",
        graph_review.graph_cbm,
        graph,
    ),
    Variant(
        "cbllm-cls",
        "CB-LLM (cls.)",
        "text",
        sequence_review.cbllm_cls,
        prefix,
    ),
    Variant(
        "dn-cbm",
        "DN-CBM",
        "vehicles",
        image_review.dn_cbm,
        image,
    ),
    Variant(
        "selective-cbm",
        "Selective CBM",
        "vehicles",
        image_review.selective_cbm,
        image,
    ),
    Variant(
        "senn",
        "SENN",
        "vehicles",
        image_review.senn,
        image,
    ),
    Variant(
        "protopnet",
        "ProtoPNet",
        "vehicles",
        image_review.protopnet,
        image,
    ),
    Variant(
        "protopool",
        "ProtoPool",
        "vehicles",
        image_review.protopool,
        image,
    ),
    Variant(
        "prototree",
        "ProtoTree",
        "vehicles",
        image_review.prototree,
        image,
    ),
    Variant(
        "pipnet",
        "PIP-Net",
        "vehicles",
        image_review.pipnet,
        image,
    ),
    Variant(
        "protgnn",
        "ProtGNN",
        "graphs",
        graph_review.protgnn,
        graph,
    ),
    Variant(
        "car",
        "CAR",
        "vehicles",
        image_review.car,
        image,
    ),
    Variant(
        "net2vec",
        "Net2Vec",
        "vehicles",
        image_review.net2vec,
        image,
    ),
    Variant(
        "network-dissection",
        "Net. Dissection",
        "vehicles",
        image_review.network_dissection,
        image,
    ),
    Variant(
        "ibd",
        "IBD",
        "vehicles",
        image_review.ibd,
        image,
    ),
    Variant(
        "cbm-zero",
        "CBM-zero",
        "vehicles",
        image_review.cbm_zero,
        image,
    ),
    Variant(
        "ace",
        "ACE",
        "vehicles",
        image_review.ace,
        image,
    ),
    Variant("mcd", "MCD", "vehicles", image_review.mcd, image),
    Variant("craft", "CRAFT", "vehicles", image_review.craft, image),
    Variant(
        "face",
        "FACE",
        "vehicles",
        image_review.face,
        image,
    ),
    Variant(
        "conceptshap",
        "ConceptSHAP",
        "vehicles",
        image_review.conceptshap,
        image,
    ),
    Variant(
        "hu-mcd",
        "HU-MCD",
        "vehicles",
        image_review.hu_mcd,
        masked_image,
    ),
    Variant(
        "mlp-sae",
        "MLP SAE",
        "text",
        sequence_review.mlp_sae,
        prefix,
    ),
    Variant(
        "residual-sae",
        "Residual SAE",
        "text",
        sequence_review.residual_sae,
        prefix,
    ),
    Variant(
        "classifsae",
        "ClassifSAE",
        "text",
        sequence_review.classifsae,
        prefix,
    ),
    Variant(
        "sasa",
        "SASA",
        "text",
        sequence_review.sasa,
        prefix,
    ),
)


# Configuration resides with the worked inputs; variant classes remain independent of it.

VARIANTS = tuple(
    case if case.extend else replace(case, extend=partial(extended, case.id))
    for case in VARIANTS
)
