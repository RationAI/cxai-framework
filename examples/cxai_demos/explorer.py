"""Dataset and predictor choices for the precomputed explorer.

Group decompositions by the original prediction function in the demo factories.
Methods sharing inputs or an extractor can still have different heads.
"""

from cxai_demos.datasets.vehicles import DRAWINGS
from cxai_demos.kandinsky import TARGETS
from cxai_demos.shape_concepts import REGION_METHODS


def _model(key, name, *methods, task=None):
    return dict(id=key, name=name, methods=list(methods or (key,)), task=task)


def _vehicle_reference(key):
    options = DRAWINGS[key]
    motorcycle = options.get("motorcycle", False)
    parts = ["wheels"]
    if not motorcycle:
        parts.append("pedals")
    parts.extend(part for part in ("helmet", "basket") if options.get(part))
    return dict(
        label="Motorcycle" if motorcycle else "Bicycle",
        facts="Parts visible · " + ", ".join(parts),
    )


def _pattern_reference(sample):
    objects = sample["objects"]
    labels = [f"{t} · {'yes' if t.lower() in objects else 'no'}" for t in TARGETS]
    return dict(label="  /  ".join(labels), facts=", ".join(objects).capitalize())


def _prefix_reference(tokens):
    direction = next((word for word in tokens if word in ("into", "from")), None)
    if direction:
        return dict(
            label=None,
            facts=f"The prefix uses “{direction}”. Either vessel is possible.",
        )
    return dict(
        label=None,
        facts="This neutral prefix has no pouring cue, drink or preposition.",
    )


def _path_reference(markers):
    marked = markers.index(1)
    neighbors = [str(n) for n in range(len(markers)) if abs(n - marked) == 1]
    return dict(
        label=None,
        facts=f"Node {marked} is marked. "
        + ("Neighbor" if len(neighbors) == 1 else "Neighbors")
        + " · "
        + ", ".join(neighbors),
    )


def _count_reference(sample):
    count = sample["count"]
    return dict(
        label=f"{'Yes' if count>=2 else 'No'} · {count} triangle{'s' if count!=1 else ''}",
        facts=", ".join(sample["objects"]).capitalize(),
    )


def explorer_datasets(data, photos, patterns, pairs, stats):
    return [
        dict(
            id="vehicles",
            name="Vehicle drawings",
            modality="Images",
            inputs=list(data["vehicles"]),
            default="x3",
            description="Four drawings show three bicycles and one motorcycle.",
            task="Which vehicle is shown? Compare the bicycle and motorcycle scores.",
            references={k: _vehicle_reference(k) for k in data["vehicles"]},
            models=[
                # These decompositions agree on the original prediction.
                _model(
                    "four-parts",
                    "Four-part classifier",
                    "ice",
                    "mcd",
                    "tcav",
                    "crp",
                    "cbm-logits",
                ),
                # image_review.field drops the basket channel. Pooling can be
                # inside the extractor or the head without changing f.
                _model(
                    "three-parts",
                    "Three-part classifier",
                    "ace",
                    "craft",
                    "conceptshap",
                    "ibd",
                    "net2vec",
                    "network-dissection",
                ),
                _model("hu-mcd", "Masked three-part classifier"),
                _model("car", "Mean RGB classifier"),
                _model("face", "Three-part probability model"),
                _model("cbm-zero", "Centered part classifier"),
                _model("cbm-prob", "Probability bottleneck"),
                _model("cem", "Concept embeddings"),
                _model("dcr", "Logical rules"),
                _model("pcbm", "Projection bottleneck"),
                _model("pcbm-h", "Hybrid projection bottleneck"),
                _model("lf-cbm", "Standardized projections"),
                _model("labo", "Weighted concept similarities"),
                _model("dn-cbm", "Rectified projections"),
                _model("selective-cbm", "Thresholded similarities"),
                _model("senn", "Input-dependent weights"),
                _model("protopnet", "Max-pooled prototypes"),
                _model("protopool", "Focal-pooled prototypes"),
                _model("prototree", "Prototype decision tree"),
                _model("pipnet", "Patch evidence classifier"),
            ],
        ),
        dict(
            id="kandinsky",
            name="Kandinsky patterns",
            modality="Images",
            inputs=list(patterns),
            default="k4",
            description="Each scene has one red, one blue and one yellow shape.",
            task="Detect a red triangle and a blue square independently. A positive logit means yes. Both or neither can be present.",
            references={k: _pattern_reference(v) for k, v in patterns.items()},
            models=[_model("shape-cnn", "Shape CNN", "ice", "mcd", *REGION_METHODS)],
        ),
        dict(
            id="triangles",
            name="Kandinsky · Count triangles",
            modality="Images",
            inputs=list(pairs),
            default=stats["examples"]["wrongFlip"],
            description="Are there at least two triangles? Ignore the diamond.",
            task="During training, orange predicted yes and purple predicted no in 97.5% of scenes. Try changing just its color.",
            references={k: _count_reference(v) for k, v in pairs.items()},
            models=[
                _model(
                    "count-cnn", "Counting CNN", "ice", "mcd", "crp", *REGION_METHODS
                )
            ],
            stats=stats,
        ),
        dict(
            id="photos",
            name="Sample photographs",
            modality="Images",
            inputs=list(photos),
            default="china",
            description="Two photographs from scikit-learn serve as examples for image classification.",
            task="Explain the two highest ImageNet scores from ResNet-50 for each photo.",
            references={
                k: dict(
                    label=None,
                    facts=("Building" if k == "china" else "Flower")
                    + " photo. Both class names are model predictions.",
                )
                for k in photos
            },
            models=[_model("resnet50", "ResNet-50 · ImageNet", "ice")],
        ),
        dict(
            id="text",
            name="Cup and pot prefixes",
            modality="Language",
            inputs=list(data["text"]),
            default="into",
            description="Four English sentence fragments describe pouring a drink or waiting.",
            task="Score “cup” and “pot” as class labels for the whole prefix.",
            references={k: _prefix_reference(v) for k, v in data["text"].items()},
            models=[
                _model(
                    "next-token",
                    "Next-token predictor",
                    "axbench",
                    "cbllm-gen",
                    task="Compare two possible next words, “cup” and “pot”, using a fixed toy predictor. Can the concepts explain which word it prefers?",
                ),
                _model(
                    "context",
                    "Contextual classifier",
                    "residual-sae",
                    "classifsae",
                    "sasa",
                ),
                _model("mlp-sae", "Residual MLP classifier"),
                _model("cbllm-cls", "Concept bottleneck classifier"),
            ],
        ),
        dict(
            id="graphs",
            name="Marked paths",
            modality="Graphs",
            inputs=list(data["graphs"]),
            default="Marked endpoint",
            description="Two path graphs have one marked node each, indicated by a dot.",
            task="Explain a single score for the whole graph.",
            references={k: _path_reference(v) for k, v in data["graphs"].items()},
            models=[
                _model(
                    "gcexplainer",
                    "Message-passing node classifier",
                    task="Compare node scores. Add 1 per unmarked neighbor and 2 per marked neighbor, then subtract 2.25.",
                ),
                _model(
                    "graph-cbm",
                    "Mean-pooled graph classifier",
                    task="Score the whole graph using the mean number of neighbors and the mean number of marked neighbors.",
                ),
                _model(
                    "protgnn",
                    "Graph prototype classifier",
                    task="Score the whole graph by comparing its average node features with two fixed prototypes.",
                ),
            ],
        ),
    ]
