"""Project each demo's evidence onto the same agent interface."""

from cxai.agent import ConceptEvidence, Evidence, explain
from cxai_demos.spatial_agent import CORNERS


def description(raw, count):
    """Collapse repeated crop labels when the namer lists each example separately."""
    label = raw.strip(" .\n").lower()
    parts = [phrase.split() for phrase in label.split(",")]
    if (
        all(len(words) == 2 for words in parts)
        and len({words[1] for words in parts}) == 1
    ):
        colors = dict.fromkeys(words[0] for words in parts)
        label = "-".join(colors) + " " + parts[0][1]
    return label.replace(",", "").capitalize() + (" pair" if count == 2 else "")


def patterns(case, names):
    concepts = []
    for t in case["terms"]:
        positions = [
            f"{label} {val:.3f}"
            for label, val in zip(
                CORNERS, (x for row in t["mask"] for x in row), strict=True
            )
            if val
        ]
        concepts.append(
            ConceptEvidence(
                description(names[t["key"]], len(positions)),
                (t["value"],),
                "Relevance by tile: " + ", ".join(positions) + ".",
            )
        )
    return Evidence(
        tuple(concepts),
        ("Yes logit",),
        case["bias"],
        decision="sign",
        signs=("Yes", "No"),
    )


def vehicles(entry):
    concepts = tuple(
        ConceptEvidence(t["name"], (t["value"],), t.get("location", ""))
        for t in entry["terms"]
        if entry["reference"] is None or abs(t["value"]) > 1e-10
    )
    return Evidence(concepts, ("Score",), entry["reference"])


def digits(entry):
    return Evidence(
        tuple(
            ConceptEvidence(
                t["name"],
                (t["value"],),
                "Location: " + t["name"].split()[0].lower() + ".",
            )
            for t in entry["terms"]
        ),
        ("Sum",),
        entry.get("reference", 0),
    )


def words(entry):
    return Evidence(
        tuple(
            ConceptEvidence(
                t["name"],
                tuple(t["values"]),
                f'Location: token “{t["token"]}”.' if t.get("token") else "",
            )
            for t in entry["blocks"]
        ),
        ("Cup", "Pot"),
        decision="highest",
    )


def selections(data):
    """Enumerate all valid selections, including cases with no recoverable terms."""
    for key in data["pairs"]["cases"]:
        yield ("pairs", *key.split("-", 2))
    for key, row in data["words"].items():
        for method in sorted(row.keys() - {"scores", "tokens"}):
            yield ("words", "toy", method, key)
    for model, spec in data["digits"]["models"].items():
        for key in spec["samples"]:
            for method in ("cbm", "ice"):
                yield ("digits", model, method, key)
    for key in data["vehicles"]:
        for method in data["vehicleMethods"]:
            yield ("vehicles", "parts", method, key)


def select(data, choice, vision=None):
    """Return the display record and its evidence. Only the latter reaches explain()."""
    dataset, model, method, key = choice
    names = {}
    if dataset == "pairs":
        row = data[dataset]["cases"]["-".join((model, method, key))]
        for t in row["terms"]:
            ref = data[dataset]["refs"][t["key"]]
            names[t["key"]] = (
                vision([ref["image"]], prompt=ref["question"]) if vision else ref["raw"]
            )
        source = patterns(row, names)
    elif dataset == "vehicles":
        row = data[dataset][key][method]
        source = vehicles(row)
    elif dataset == "digits":
        row = data[dataset]["models"][model]["samples"][key][method]
        source = digits(row)
    elif dataset == "words":
        row = data[dataset][key][method]
        source = words(row)
    else:
        raise ValueError("Unknown dataset")
    return row, source, names


def meeting_run(data, choice, agent, vision=None):
    if tuple(choice) not in selections(data):
        raise ValueError("Unknown demo selection")
    _, source, names = select(data, choice, vision)
    return dict(names=names, trace=explain(source, agent))
