"""Shared configurations for the offline explorer and the interactive notebook."""

from cxai_demos.datasets import graphs, text, vehicles
from cxai_demos.index import masked_image
from cxai_demos.models.vehicles import CHANNEL_NAMES, PART_NAMES
from cxai_demos.report import explain


def concept_names(case, k):
    named = {
        "ice": vehicles.CONCEPTS,
        "mcd": (*vehicles.CONCEPTS, "Basket (residual)"),
        "tcav": vehicles.CONCEPTS,
        "crp": CHANNEL_NAMES,
        "cbm-logits": PART_NAMES,
        "axbench": text.CONCEPTS,
        "cbllm-gen": text.CONCEPTS,
    }
    return named.get(case.id, tuple(f"Concept {i + 1}" for i in range(k)))


def run_pair(case, x):
    original = case.make()
    extended = case.extend(original)
    reports = tuple(
        explain(method, x, allow_undefined_maps=True) for method in (original, extended)
    )
    return original, extended, reports


def score_name(case):
    if case.id in {"axbench", "cbllm-gen"}:
        return "Next-token logit"
    return {
        "cbm-zero": "Centered logit",
        "face": "Class probability",
        "dcr": "Class truth degree",
        "pipnet": "Class evidence",
        "prototree": "Class probability",
    }.get(case.id, "Class logit")


def _named_input(dataset, key):
    samples = dataset()
    if key not in samples:
        raise ValueError(f"unknown input {key!r}; choose from {tuple(samples)}")
    return samples[key]


def target_choices(case, x=None, *, prefix_key="into", nodes=(1, 2)):
    """Resolve the same input for each class, next token or designated node."""
    if case.domain == "vehicles":
        if isinstance(x, str):
            x = _named_input(vehicles.dataset, x)
        if x is None:
            x = case.sample()
        if case.id == "hu-mcd" and not isinstance(x, tuple):
            x = masked_image(x)
        choices = [(name, case.for_image_class(name), x) for name in vehicles.CLASSES]
    elif case.domain == "text":
        if x is None:
            x = _named_input(text.dataset, prefix_key)
        elif isinstance(x, str):
            x = text.dataset().get(x, text.tokenize(x))
        choices = [(name, case.for_text(name, tokens=x), x) for name in text.TARGETS]
    else:
        if isinstance(x, str):
            x = _named_input(graphs.dataset, x)
        if x is None:
            x = case.sample()
        if case.id != "gcexplainer":
            return [("Graph score", case, x)]
        graph = x.graph if isinstance(x, graphs.NodeQuery) else x
        if len(nodes) != 2 or nodes[0] == nodes[1]:
            raise ValueError("choose two different graph nodes")
        choices = [(f"Node {i}", case, graphs.NodeQuery(graph, i)) for i in nodes]

    return choices
