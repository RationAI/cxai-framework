"""Compare the recovered and original scores using the full attribution vector."""

from collections.abc import Collection, Sequence
from math import fsum

from .rules import Rule, Scores, number


def report(
    rule: Rule,
    original: Scores,
    attributions: Sequence[Scores],
    selected: Collection[int],
):
    """Recover from all terms. A missing term and a zero sum are different facts."""
    original_label = rule.format(original)
    for values in attributions:
        rule.format(values)
    ids = set(selected)
    if len(ids) != len(selected) or not ids.issubset(range(len(attributions))):
        raise ValueError("Selected indices must be distinct and in range")
    if not attributions:
        raise ValueError("Expected a nonempty attribution sequence")
    parts = []
    omitted = [v for i, v in enumerate(attributions) if i not in ids and any(v)]
    if rule.bias is None:
        if len(original) != 1:
            raise ValueError("The minimum rule expects one target")
        minimum = min(v for (v,) in attributions)
        recovered = (minimum,)
        limiting = {i for i, (v,) in enumerate(attributions) if v == minimum}
        if not limiting <= ids:
            parts.append("The selection omits at least one minimum.")
        elif len(limiting) > 1:
            parts.append(
                "The selected terms tie for the minimum."
                if ids == limiting
                else "Several selected terms tie for the minimum."
            )
        rule_text = "The lowest rule value sets the score."
    else:
        recovered = tuple(
            fsum([rule.bias, *column]) for column in zip(*attributions, strict=True)
        )
        if omitted:
            extra = tuple(map(fsum, zip(*omitted, strict=True)))
            amount = (
                number(extra[0], True)
                if len(extra) == 1
                else rule.format(extra, signed=True)
            )
            parts.append(f"The other concepts contribute {amount} in total.")
        if abs(rule.bias) >= 1e-10:
            parts.append(f"The starting score is {number(rule.bias)}.")
        rule_text = (
            f"Add all signed attributions to the starting score of {number(rule.bias)}."
        )
    recovered_label = rule.format(recovered)
    value = number(recovered[0]) if len(recovered) == 1 else recovered_label
    target = number(original[0]) if len(original) == 1 else original_label
    if original_label == recovered_label and any(
        (a > 0) != (b > 0) for a, b in zip(original, recovered, strict=True)
    ):
        value, target = str(recovered), str(original)
        parts.append(
            f"The recovered and model scores differ around zero ({value} versus {target})."
        )
    elif original_label == recovered_label:
        parts.append(
            f"The recovered score matches the model’s score of {value}."
            if len(original) == 1
            else f"The explanation recovers both model scores ({value})."
        )
    else:
        parts.append(f"The explanation gives {value}, but the model gives {target}.")
    return dict(
        original=original_label,
        recovered=recovered_label,
        rule=rule_text,
        text=" ".join(parts),
    )
