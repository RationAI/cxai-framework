"""Describe selected attributions without seeing the model prediction."""

from collections.abc import Mapping

from .rules import Rule, Scores, number

Terms = Mapping[int, tuple[str, Scores]]


def _clause(rule, description, values, subject_word):
    # A complete observation gets a separate effect sentence. Short location
    # phrases connect directly to the effect.
    subject = description
    if description.endswith("."):
        subject += " " + (subject_word or "It")
    elif subject_word is not None:
        subject += " and"
    if rule.bias is None:
        return f"{subject} limits the score to {number(values[0])}"
    effects = []
    for target, v in zip(rule.targets, values, strict=True):
        label = (
            "the score"
            if target == "Score"
            else "the sum"
            if target == "Sum"
            else f"the {target.removesuffix(' logit')} score"
        )
        if not v:
            effects.append(f"leaves {label} unchanged")
        else:
            effects.append(
                f"{'raises' if v > 0 else 'lowers'} {label} by {number(abs(v))}"
            )
    if len(values) > 1 and len(set(values)) == 1 and values[0]:
        labels = " and ".join(rule.targets)
        effects = [
            f"{'raises' if values[0]>0 else 'lowers'} the scores for {labels} by {number(abs(values[0]))} each"
        ]
    return f"{subject} {' and '.join(effects)}"


def _sentence(clause):
    return clause[:1].upper() + clause[1:] + "."


def write(rule: Rule, selected: Terms, *, subject_word="It"):
    """Choose narrative order from the rule and indexed description–attribution pairs."""
    # Trace the input by concept ID, which also breaks ties independently of call order.
    terms = [selected[i] for i in sorted(selected)]
    rows = [
        dict(description=p, value=rule.format(a, signed=rule.bias is not None))
        for p, a in terms
    ]
    if rule.bias is not None and len(rule.targets) == 1 and terms:
        # Sort stably, then put the sign of the strongest term first.
        ranked = sorted(terms, key=lambda pair: -abs(pair[1][0]))
        positive = ranked[0][1][0] > 0

        def group(pair):
            v = pair[1][0]
            return 2 if not v else int((v > 0) != positive)

        terms = sorted(ranked, key=group)
    clauses = [_clause(rule, p, a, subject_word) for p, a in terms]
    if len(terms) == 2 and len(rule.targets) == 1 and rule.bias is not None:
        (_, (first,)), (_, (second,)) = terms
        if first * second < 0:
            verb = "partly offsetting" if abs(second) < abs(first) else "cancelling"
            effect = "increase" if first > 0 else "decrease"
            clauses[1] += f", {verb} this {effect}"
    sentences = [
        _sentence(c if i == 0 else c.removeprefix("the concept "))
        for i, c in enumerate(clauses)
    ]
    text = " ".join(sentences) or "No concept met the selection rule."
    return dict(rows=rows, text=text)
