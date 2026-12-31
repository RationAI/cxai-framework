"""Controlled completions with independent checks of prediction, recovery and wording."""

from dataclasses import dataclass
from math import isclose

from cxai.agents.verbalization import additive_reference
from cxai_demos.datasets import text
from cxai_demos.report import explain
from cxai_demos.text_instances import extend_text_axbench, text_axbench
from cxai_demos.word_choice import compare_words, direction_pair, paired_evidence


@dataclass(frozen=True)
class Task:
    title: str
    candidates: tuple[str, str]
    prefix: str
    concepts: tuple[str, str]
    cues: tuple[str, str, str]
    asks_source: bool = False


TASKS = {
    "tea": Task(
        "Pouring tea",
        ("cup", "pot"),
        "She poured tea into the",
        ("Pouring", "Beverage"),
        ("poured", "tea", "into"),
    ),
    "mail": Task(
        "Sending mail",
        ("Ava", "Ben"),
        "She sent the letter to",
        ("Sending", "Mail"),
        ("sent", "letter", "to"),
    ),
    "file": Task(
        "Moving a file",
        ("Work", "Home"),
        "She moved the photo from",
        ("Moving", "File"),
        ("moved", "photo", "from"),
        True,
    ),
}


def outcome(task, reverse, direction):
    """The story specifies the answer. The predictor only recognizes three cue types."""
    source, destination = task.candidates if reverse else task.candidates[::-1]
    fact = f"Source: {source}. Destination: {destination}."
    words = (fact + " " + task.prefix).split()
    # Map the surface vocabulary to the same three channels as the pouring example.
    codes = dict(
        zip(
            task.cues,
            ("poured", "tea", "from" if task.asks_source else "into"),
            strict=True,
        )
    )
    encoded = tuple(codes.get(token, "she") for token in words)
    targets = {}
    for key in text.TARGETS:
        method = (
            direction_pair(key)[1]
            if direction
            else extend_text_axbench(text_axbench(key))
        )
        row = explain(method, encoded)
        targets[key] = (None, dict(row, bias=additive_reference(method)))
    concepts = [*task.concepts, *(["Direction"] if direction else [])]
    blocks = paired_evidence(dict(targets=targets, concepts=concepts), words)
    rows = [pair[1] for pair in targets.values()]
    scores = [float(row["f"]) for row in rows]
    recovered = [float(row["recovered"]) for row in rows]
    answer = source if task.asks_source else destination
    return dict(
        tokens=words,
        reports=[
            {
                key: value.tolist() if hasattr(value, "tolist") else value
                for key, value in row.items()
            }
            for row in rows
        ],
        fact=fact,
        prefix=task.prefix,
        answer=answer,
        candidates=task.candidates,
        scores=scores,
        recovered=recovered,
        blocks=blocks,
        correct=task.candidates[scores.index(max(scores))] == answer,
        faithful=all(
            isclose(a, b, abs_tol=1e-9) for a, b in zip(scores, recovered, strict=True)
        ),
    )


def gallery(recordings):
    """Reuse the same recorded calls only for identical prompts and evidence."""
    examples = {}
    for key, task in TASKS.items():
        states = {}
        for reverse in (False, True):
            for direction in (True, False):
                trial = outcome(task, reverse, direction)
                replay = recordings[key + str(int(direction))]
                trace = compare_words(trial["blocks"])
                if [s["inputs"][0] for s in trace["stages"]] != replay["inputs"]:
                    raise ValueError(f"Stale reader evidence for {key}")
                for writer in replay["writers"]:
                    flags = trial["correct"], trial["faithful"], writer["accurate"]
                    code = "".join(str(int(v)) for v in flags)
                    states[code] = dict(
                        **trial,
                        reader=replay["reader"],
                        inputs=replay["inputs"],
                        reads=replay["reads"],
                        writer=writer,
                        mistake=replay["mistake"],
                    )
        if len(states) != 8:
            raise ValueError(f"Expected all eight combinations for {key}")
        examples[key] = dict(
            title=task.title, asksSource=task.asks_source, states=states
        )
    return examples
