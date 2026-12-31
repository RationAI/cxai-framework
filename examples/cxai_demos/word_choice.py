"""Contrast two continuations using only paired concept evidence."""

from math import fsum, isclose

import torch

from cxai.agents.verbalization import additive_reference
from cxai.methods.axbench import AxBenchDiM
from cxai_demos.datasets import text
from cxai_demos.models import text as predictor
from cxai_demos.report import explain
from cxai_demos.text_instances import extend_text_axbench

READER = (
    "Turn the line into a short sentence describing how this token affects the "
    "two scores. Quote the token. Preserve the supplied numbers."
)
WRITER = (
    "Combine the supplied sentences into a short explanation. "
    "Group equal effects in one sentence and describe any contrasting effects "
    "in a separate sentence. Keep the quoted words and all score changes. "
    "Do not draw any conclusions."
)


def direction_pair(target):
    """Add a signed into-versus-from probe. Keep the predictor and calibration fixed."""
    model = predictor.sequence_model(target)

    def state(word):
        return model.h((word,))[-1]

    neutral = state("she")
    original = AxBenchDiM.from_means(
        model.h,
        model.g,
        positive=torch.stack(
            [state("poured"), (state("tea") + state("water")) / 2, state("into")]
        ),
        comparison=torch.stack([neutral, neutral, state("from")]),
    )
    return original, extend_text_axbench(original)


def direction_sample(tokens, inventory):
    targets = {}
    for target in text.TARGETS:
        pair = direction_pair(target)
        rows = []
        for method in pair:
            row = explain(method, tokens)
            rows.append(
                dict(row, undefined=row.undefined_maps, bias=additive_reference(method))
            )
        targets[target] = rows
    return dict(
        concepts=[*text.CONCEPTS, "Direction"],
        components=inventory(*pair),
        targets=targets,
    )


def paired_evidence(sample, tokens):
    """Two signed terms per named block and its first peak detector response."""
    a, b = (sample["targets"][name][1] for name in text.TARGETS)
    if not isclose(a["bias"], b["bias"], abs_tol=1e-10):
        raise ValueError("comparison assumes the same reference for both words")
    field = torch.as_tensor(a["native_maps"], dtype=torch.float64)
    torch.testing.assert_close(
        field, torch.as_tensor(b["native_maps"], dtype=torch.float64)
    )
    if field.shape != (len(tokens), len(sample["concepts"])):
        raise ValueError("expected one response per token and concept")
    blocks = []
    for i, (name, first, second) in enumerate(
        zip(sample["concepts"], a["phi"], b["phi"], strict=True)
    ):
        peak = int(field[:, i].abs().argmax())
        token = tokens[peak] if field[peak, i] != 0 else None
        values = [0.0 if abs(v) < 1e-10 else float(v) for v in (first, second)]
        blocks.append(
            dict(name=name, values=values, token=token, index=peak if token else None)
        )
    return blocks


def compare_words(blocks, agent=None):
    """Independent block readers followed by a writer with no model access."""
    stages = []
    for block in blocks:
        a, b = block["values"]
        if a == b == 0:
            continue
        name = block["name"]
        effect = (
            f"both scores {a:+.4g}"
            if isclose(a, b, abs_tol=1e-10)
            else f"first score {a:+.4g}, second score {b:+.4g}"
        )
        cues = [
            f"{name} · peak token “{block['token']}” · {effect}."
            if block["token"]
            else f"{name} · {effect}."
        ]
        raw = agent(READER, tuple(cues)) if agent else " ".join(cues)
        stages.append(dict(title=name, inputs=cues, raw=raw))
    inputs = [s["raw"] for s in stages]
    summary = agent(WRITER, tuple(inputs)) if agent and inputs else " ".join(inputs)
    gap = fsum(block["values"][0] - block["values"][1] for block in blocks)
    return dict(
        stages=stages,
        summary=summary or "Neither word gets a nonzero concept term.",
        gap=gap,
        reader=READER if agent else None,
        writer=WRITER if agent and inputs else None,
    )
