# Evaluation and paper exports

Run from the repository root.

```sh
uv run python paper/build.py
uv run python paper/build.py --check --verify
```

The first command writes only to [generated/](generated/). The second recomputes
the reports in memory, checks the saved files and runs the evaluation tests.
Neither command needs a manuscript checkout.

## What the evaluation reads

The [method classes](../src/cxai/methods) declare their components and the
parameters they share. Each class docstring starts with the display name and
includes two ordinary lines for readers, `Family:` and `Citation:`. The report
groups methods by family and counts distinct publication URLs. Methods from
the same publication use the same citation URL.

[Notation](notation.py) translates operations and spaces into table abbreviations.
[Tables](tables.py) groups the results of the public comparison API. The
[worked examples](examples.py) evaluate the vehicles, DCR rule and leakage examples.

```python
from cxai import compare, guarantees
from cxai.methods import ICE

print(guarantees(ICE))
for name, result in compare("ice", "mcd", "tcav").items():
    print(name, result.guarantees())
```

A class guarantee applies to every admissible realization under the component
contracts. A fitted object can satisfy additional conditions. An unknown
result means the structural checks cannot establish the claim. Use
[held-out evaluation](../experiments/study.md) to measure errors on data.

## Outputs

- [guarantees.csv](generated/guarantees.csv) shows reconstruction, induced and
  original recovery, additional assumptions, and available changes. The first
  three results apply before changes.
- [coding.csv](generated/coding.csv) records component codes and theorem marks.
  G denotes a grid, ~ a native scale, vertical bars an absolute value, and a
  dash an unspecified component. A slash separates operations.
- [audit.json](generated/audit.json) contains the references, components, reasons,
  totals and numerical examples.
- [results.tex](generated/results.tex) contains table bodies, numerical values
  and chart data. It omits the former construction catalogue and provenance
  marks. Older drafts that use those macros need updating before importing it.
