"""Project each demo's evidence onto the same agent interface."""

from cxai.agents import explain, peak_location, read, report


def description(raw):
    """Normalize a list of labels without inferring multiplicity from a map."""
    names = {part.strip() for part in raw.strip(" .\n").split(",") if part.strip()}
    return ", ".join(sorted(names, key=str.casefold)).capitalize()


def lookup(data, choice):
    dataset, model, method, key = choice
    if dataset == "birds":
        return data["birds"]["images"][key]
    if dataset == "pairs":
        return data["pairs"]["cases"]["-".join((model, method, key))]
    if dataset == "digits":
        return data["digits"]["models"][model]["samples"][key][method]
    return data[dataset][key][method]


def digit_relevance(out):
    """Split each bounded relevance across sides by absolute contribution."""
    import numpy as np

    relevance = -np.expm1(-np.abs(out["phi"]))
    weights = np.abs(np.asarray(out["by_side"], dtype=float)).T[:, None, :]
    total = weights.sum(axis=-1, keepdims=True)
    shares = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
    return relevance.tolist(), shares * relevance[:, None, None]


def prepare(data, choice, *, with_peaks=True):
    """Project the current realization into reader inputs and separate score triples."""
    from math import expm1, fsum
    from cxai.agents import Rule
    from build_explorer import unpack
    import numpy as np

    dataset, model, method, key = choice
    tokens = None
    if dataset == "pairs":
        row = data[dataset]["cases"]["-".join((model, method, key))]
        fields = row["concepts"]
        labels = [data["pairs"]["pairNames"][t["key"]] for t in fields]
        maps = [np.asarray(t["relevance"]) for t in fields]
        presence = [
            float(any(v for line in t["support"] for v in line)) for t in fields
        ]
        relevance = [fsum(m.flat) for m in maps]
        values = [(t["value"],) for t in fields]
        rule = Rule(("Yes logit",), row["bias"])
        scores = (
            (row["score"],),
            (row["f_A"],),
            (fsum([row["bias"], *(a[0] for a in values)]),),
        )
        note = "Presence is one for a nonempty mask. Relevance is the sum of the four tile weights."
    elif dataset == "birds":
        row = data["birds"]["images"][key]
        labels = data["birds"]["names"]
        presence = row["c"]
        values = [(v,) for v in row["phi"]]
        relevance = row["r"]
        maps = row["relevance_maps"]
        rule = Rule(("Score",), row["bias"])
        scores = ((row["score"],), (row["f_A"],), (row["recovered"],))
        note = (
            "Keep the three strongest positive relevances, including ties at the cutoff. "
            "Relevance is 1 − exp(−|attribution|). "
            "Presence 0.5 corresponds to the training mean."
        )
    elif dataset == "vehicles":
        row = data[dataset][key][method]
        out = unpack(row["numeric"])
        terms = row["terms"]
        labels = [t["name"] for t in terms]
        presence = out["c"]
        values = [(v,) for v in out["phi"]]
        maps = np.array(out["relevance_maps"])
        relevance = out.get("r")
        note = "Relevance is the total mass of a concept’s relevance map."
        # A published sensitivity and the extension's relevance can differ.
        if relevance is None or not np.allclose(maps.sum((0, 1)), relevance):
            relevance = [-expm1(-abs(v)) for v in out["phi"]]
            if not np.allclose(maps.sum((0, 1)), relevance):
                raise ValueError("Relevance maps disagree with the magnitude extension")
            note += " Selection uses the map's bounded relevance, 1 − exp(−|attribution|), rather than the separate native scores."
        maps = np.moveaxis(maps, -1, 0)
        induced = out["f_A"]
        if isinstance(induced, list):
            induced = induced[list(row["scores"]).index(row["answer"])]
        rule = Rule(("Score",), row["reference"])
        scores = ((row["scores"][row["answer"]],), (induced,), (row["recovered"],))
    elif dataset == "digits":
        parent = data["digits"]["models"][model]
        sample = parent["samples"][key]
        row = sample[method]
        out = row["output"]
        values = [(v,) for v in out["phi"]]
        labels = [
            f"Digit {i}"
            for i in (parent["axes"] if method == "ice" else list(range(10)) * 2)
        ]
        presence = out.get("c", [float(v > 0) for v in out.get("native_scores", [])])
        relevance, maps = digit_relevance(out)
        rule = Rule(("Sum",))
        scores = ((sample["answer"],), (out["f_A"],), (out["recovered"],))
        note = "The demo reads positive activations as present. Relevance is 1 − exp(−|attribution|), split by absolute contribution on each side."
    elif dataset == "words":
        parent = data["words"][key]
        row = parent[method]
        out, other = row["outputs"]
        if not all(np.allclose(out[k], other[k]) for k in ("c", "r", "relevance_maps")):
            raise ValueError("The two targets require separate readings")
        labels = [t["name"] for t in row["blocks"]]
        presence = out["c"]
        relevance = out["r"]
        tokens = parent["tokens"]
        maps = np.asarray(out["relevance_maps"]).T
        values = list(zip(out["phi"], other["phi"], strict=True))
        rule = Rule(("Cup", "Pot"))
        scores = (
            tuple(parent["scores"]),
            (out["f_A"], other["f_A"]),
            (out["recovered"], other["recovered"]),
        )
        note = "Both targets share the same relevance map. A peak marks where the model uses a concept, which may differ from where it is detected."
    else:
        raise ValueError("Unknown dataset")
    peaks = (
        [peak_location(m, tokens=tokens) for m in maps]
        if with_peaks
        else [None] * len(labels)
    )
    observations = list(zip(labels, presence, peaks, strict=True))
    return row, labels, rule, scores, observations, relevance, values, note


def selections(data):
    """Enumerate all valid selections, including cases with no recoverable terms."""
    for key in data.get("birds", {}).get("images", {}):
        yield ("birds", "resnet18", "lf-cbm", key)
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


def _run(data, choice, agent, *, threshold=0.0):
    row, names, rule, scores, observations, relevance, values, note = prepare(
        data, choice
    )
    if choice[0] == "birds":
        threshold = max(threshold, sorted(relevance, reverse=True)[2])
    trace = explain(
        rule,
        relevance,
        values,
        lambda i: read(*observations[i], call=agent, centered=choice[0] == "birds"),
        threshold=threshold,
    )
    trace.update(
        reporter=report(rule, scores[0], values, trace["selected"]),
        induced=rule.format(scores[1]),
        totals=list(scores[2]),
        note=note,
        threshold=threshold,
    )
    return row, dict(names=names, trace=trace)


def meeting_run(data, choice, agent=None, *, threshold=0.0):
    if tuple(choice) not in selections(data):
        raise ValueError("Unknown demo selection")
    return _run(data, choice, agent, threshold=threshold)[1]


def run_all(data, agent=None):
    from meeting_realizations import describe

    for choice in selections(data):
        row, result = _run(data, choice, agent)
        row["trace"] = result["trace"]
        describe(choice, row)


def coverage_data(rule, original, values, reader_inputs, observed):
    """Prepare a scalar additive explanation for instant changes of coverage.

    Keep verbal observations separate from readers based on measured peaks only.
    All score checks use the full, unrounded attribution vector.
    """
    if rule.bias is None or len(rule.targets) != 1:
        return None
    effects = [v for (v,) in values]
    if not any(effects):
        return None
    ids = set(observed)
    extra = {}
    for i, effect in enumerate(effects):
        if not effect or i in ids:
            continue
        reader = read(*reader_inputs(i))
        extra[i] = dict(
            index=i, name=reader["name"], inputs=reader["inputs"], measured=True
        )
        # Keep names and token strings in their original case.
        text = reader["description"]
        extra[i]["description"] = text[0].upper() + text[1:] + "."
    return dict(
        target=rule.targets[0],
        effects=effects,
        extra=extra,
        fullReport=report(rule, original, values, range(len(values))),
    )


def add_coverage(data, recordings):
    for path, trace in recordings.items():
        choice = path.split("/")
        if choice[0] == "words":
            continue
        row, _, rule, scores, inputs, _, values, _ = prepare(data, choice)
        row["coverage"] = coverage_data(
            rule, scores[0], values, inputs.__getitem__, trace["selected"]
        )
