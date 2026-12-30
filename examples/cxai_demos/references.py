"""Read the two bibliographic fields displayed by the examples and reports."""

from inspect import getdoc


def doc_field(method, field):
    values = [
        line.removeprefix(field + ": ").strip("<>")
        for line in (getdoc(method) or "").splitlines()
        if line.startswith(field + ": ")
    ]
    if len(values) != 1 or not values[0]:
        raise ValueError(f"{method.__name__} needs one {field} line")
    return values[0]
