"""Runnable cases keyed by the variant identifiers in the manuscript."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

from cxai.assembly import Method
from cxai.datasets import graphs, text, vehicles
from cxai_demos import graph_review, image_review, sequence_review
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
    paper: str
    family: str
    domain: str
    make: Callable[[], Method]
    sample: Callable
    extend: Callable[[Method], None] | None = None
    image_class: str | None = None
    text_target: str | None = None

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
            extension = partial(
                extended, self.id, reference_length=len(tokens)
            )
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
            return f"../src/cxai/variants/{self.id.replace('-', '_')}.py"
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
        "https://proceedings.mlr.press/v119/koh20a.html",
        "supervised-ante",
        "vehicles",
        partial(vehicle_cbm, y=0),
        image,
        extend_vehicle_cbm,
    ),
    Variant(
        "tcav",
        "TCAV",
        "https://proceedings.mlr.press/v80/kim18d.html",
        "supervised-post",
        "vehicles",
        partial(vehicle_tcav, y=0),
        image,
        extend_vehicle_tcav,
    ),
    Variant(
        "ice",
        "ICE",
        "https://doi.org/10.1609/aaai.v35i13.17389",
        "unsupervised-post",
        "vehicles",
        partial(vehicle_ice, y=0),
        image,
        extend_vehicle_ice,
    ),
    Variant(
        "crp",
        "CRP",
        "https://doi.org/10.1038/s42256-023-00711-8",
        "unsupervised-post",
        "vehicles",
        partial(vehicle_crp, y=0),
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
        "https://proceedings.mlr.press/v119/koh20a.html",
        "supervised-ante",
        "vehicles",
        image_review.cbm_prob,
        image,
    ),
    Variant(
        "cem",
        "CEM",
        "https://arxiv.org/abs/2209.09056",
        "supervised-ante",
        "vehicles",
        image_review.cem,
        image,
    ),
    Variant(
        "dcr",
        "DCR",
        "https://proceedings.mlr.press/v202/barbiero23a.html",
        "supervised-ante",
        "vehicles",
        image_review.dcr,
        image,
    ),
    Variant(
        "pcbm",
        "PCBM",
        "https://openreview.net/forum?id=nA5AZ8CEyow",
        "supervised-ante",
        "vehicles",
        image_review.pcbm,
        image,
    ),
    Variant(
        "pcbm-h",
        "PCBM-h",
        "https://openreview.net/forum?id=nA5AZ8CEyow",
        "supervised-ante",
        "vehicles",
        image_review.pcbm_h,
        image,
    ),
    Variant(
        "lf-cbm",
        "LF-CBM",
        "https://arxiv.org/abs/2304.06129",
        "supervised-ante",
        "vehicles",
        image_review.lf_cbm,
        image,
    ),
    Variant(
        "labo",
        "LaBo",
        "https://arxiv.org/abs/2211.11158",
        "supervised-ante",
        "vehicles",
        image_review.labo,
        image,
    ),
    Variant(
        "graph-cbm",
        "Graph CBM",
        "https://arxiv.org/abs/2603.02025v1",
        "supervised-ante",
        "graphs",
        graph_review.graph_cbm,
        graph,
    ),
    Variant(
        "cbllm-cls",
        "CB-LLM (cls.)",
        "https://proceedings.iclr.cc/paper_files/paper/2025/hash/de4ce91dfe56b919ee1c228d6a78f866-Abstract-Conference.html",
        "supervised-ante",
        "text",
        sequence_review.cbllm_cls,
        prefix,
    ),
    Variant(
        "dn-cbm",
        "DN-CBM",
        "https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/09973.pdf",
        "unsupervised-ante",
        "vehicles",
        image_review.dn_cbm,
        image,
    ),
    Variant(
        "selective-cbm",
        "Selective CBM",
        "https://openreview.net/forum?id=PMO30TLI4l",
        "unsupervised-ante",
        "vehicles",
        image_review.selective_cbm,
        image,
    ),
    Variant(
        "senn",
        "SENN",
        "https://proceedings.neurips.cc/paper_files/paper/2018/file/3e9f0fc9b2f89e043bc6233994dfcf76-Paper.pdf",
        "unsupervised-ante",
        "vehicles",
        image_review.senn,
        image,
    ),
    Variant(
        "protopnet",
        "ProtoPNet",
        "https://proceedings.neurips.cc/paper/2019/hash/adf7ee2dcf142b0e11888e72b43fcb75-Abstract.html",
        "unsupervised-ante",
        "vehicles",
        image_review.protopnet,
        image,
    ),
    Variant(
        "protopool",
        "ProtoPool",
        "https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/3240_ECCV_2022_paper.php",
        "unsupervised-ante",
        "vehicles",
        image_review.protopool,
        image,
    ),
    Variant(
        "prototree",
        "ProtoTree",
        "https://arxiv.org/abs/2012.02046",
        "unsupervised-ante",
        "vehicles",
        image_review.prototree,
        image,
    ),
    Variant(
        "pipnet",
        "PIP-Net",
        "https://openaccess.thecvf.com/content/CVPR2023/html/Nauta_PIP-Net_Patch-Based_Intuitive_Prototypes_for_Interpretable_Image_Classification_CVPR_2023_paper.html",
        "unsupervised-ante",
        "vehicles",
        image_review.pipnet,
        image,
    ),
    Variant(
        "protgnn",
        "ProtGNN",
        "https://ojs.aaai.org/index.php/AAAI/article/view/20898",
        "unsupervised-ante",
        "graphs",
        graph_review.protgnn,
        graph,
    ),
    Variant(
        "car",
        "CAR",
        "http://www.proceedings.com/068431-0188.html",
        "supervised-post",
        "vehicles",
        image_review.car,
        image,
    ),
    Variant(
        "net2vec",
        "Net2Vec",
        "https://arxiv.org/abs/1801.03454",
        "supervised-post",
        "vehicles",
        image_review.net2vec,
        image,
    ),
    Variant(
        "network-dissection",
        "Net. Dissection",
        "https://arxiv.org/abs/1704.05796",
        "supervised-post",
        "vehicles",
        image_review.network_dissection,
        image,
    ),
    Variant(
        "ibd",
        "IBD",
        "https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Antonio_Torralba_Interpretable_Basis_Decomposition_ECCV_2018_paper.pdf",
        "supervised-post",
        "vehicles",
        image_review.ibd,
        image,
    ),
    Variant(
        "cbm-zero",
        "CBM-zero",
        "https://proceedings.mlr.press/v280/wang25b.html",
        "supervised-post",
        "vehicles",
        image_review.cbm_zero,
        image,
    ),
    Variant(
        "ace",
        "ACE",
        "https://proceedings.neurips.cc/paper/2019/hash/77d2afcb31f6493e350fca61764efb9a-Abstract.html",
        "unsupervised-post",
        "vehicles",
        image_review.ace,
        image,
    ),
    Variant(
        "mcd",
        "MCD",
        "https://openreview.net/forum?id=KxBQPz7HKh",
        "unsupervised-post",
        "vehicles",
        image_review.mcd,
        image,
    ),
    Variant(
        "craft",
        "CRAFT",
        "https://arxiv.org/abs/2211.10154",
        "unsupervised-post",
        "vehicles",
        image_review.craft,
        image,
    ),
    Variant(
        "face",
        "FACE",
        "https://proceedings.neurips.cc/paper_files/paper/2025/hash/3e59c3d09840b4e40a21a1f2ea771f89-Abstract-Conference.html",
        "unsupervised-post",
        "vehicles",
        image_review.face,
        image,
    ),
    Variant(
        "conceptshap",
        "ConceptSHAP",
        "https://papers.nips.cc/paper_files/paper/2020/file/ecb287ff763c169694f682af52c1f309-Paper.pdf",
        "unsupervised-post",
        "vehicles",
        image_review.conceptshap,
        image,
    ),
    Variant(
        "hu-mcd",
        "HU-MCD",
        "https://arxiv.org/abs/2503.18629",
        "unsupervised-post",
        "vehicles",
        image_review.hu_mcd,
        masked_image,
    ),
    Variant(
        "mlp-sae",
        "MLP SAE",
        "https://transformer-circuits.pub/2023/monosemantic-features/index.html",
        "unsupervised-post",
        "text",
        sequence_review.mlp_sae,
        prefix,
    ),
    Variant(
        "residual-sae",
        "Residual SAE",
        "https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html",
        "unsupervised-post",
        "text",
        sequence_review.residual_sae,
        prefix,
    ),
    Variant(
        "classifsae",
        "ClassifSAE",
        "https://aclanthology.org/2026.findings-eacl.129/",
        "unsupervised-post",
        "text",
        sequence_review.classifsae,
        prefix,
    ),
    Variant(
        "sasa",
        "SASA",
        "https://arxiv.org/abs/2606.06333",
        "unsupervised-post",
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
