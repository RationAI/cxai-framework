# Evaluation

Open [evaluation.ipynb](evaluation.ipynb) for the two experiments, the finite examples and the export check. Run all cells in the environment created by `uv sync` from the repository root. No model downloads or TeX installation are needed.

## From methods to results

1. [Method classes](../src/cxai/methods) declare spaces, operations and shared parameters. The choice of configuration, family and primary source come from the literature review. [Notation](notation.py) supplies display abbreviations and citation keys.
2. [Dataset export](dataset.py) writes [coding.csv](generated/coding.csv) and [guarantees.csv](generated/guarantees.csv). The [structural checks](../src/cxai/evaluation/guarantees.py) and [evaluation protocol](assessment.py) inspect the actual components before abbreviation. [Numerical examples](examples.py) write [examples.csv](generated/examples.csv) with JSON values for arrays and scalars.
3. [Analysis](analysis.py) joins the first two files on `key`. [Tables](tables.py), [worked comparisons](worked.py) and the [vector chart](chart.tex) use the reloaded data. [results.tex](generated/results.tex) contains the manuscript inputs. [audit.json](generated/audit.json) collects the joined records, group membership and totals.

The published tables can be rebuilt using the Python standard library alone.

```python
from paper.analysis import load, recovery_groups, totals
from paper.build import render

rows, examples = load()
print(recovery_groups(rows))
print(totals(rows))
tex = render(rows, examples)["results.tex"]
```

## Reading a row

The families are supervised and unsupervised ante hoc (AS, AU) and post hoc (PS, PU). A dash leaves a component unspecified. A tilde marks a native scale, G a grid operation and a slash separates multiple operations at one position. The decoder D is paired with the encoder specified by Ei. Parameters shared by operations matter even when the printed codes are the same.

The three exact checks report `guaranteed`, `unknown` or `unavailable`. Only the first establishes an identity. The transfer group adds missing affine terms and their recovery rule. Conditional results require a stronger assumption or a changed target or layer. Presence marks distinguish an available comparison (y), equal errors (=) and two zero errors (0). For a native-only score these marks refer to the invertible rescaling. The two map checks test opposite directions of dependence.

The checks establish consequences of the reviewed contracts. They cannot verify that a class covers every realization allowed by a publication. The historical recoding is separate. Use [held-out evaluation](../experiments/study.md) to measure a fitted model on data.

## Regenerate or check

From the repository root run

```sh
uv run python -m paper.build
uv run python -m paper.build --check --verify
uv run jupyter lab paper/evaluation.ipynb
```

The first command updates the exports. Re-execute and save the notebook after changes. To publish to a manuscript checkout, pass the directory containing its main source.

```sh
uv run python -m paper.build --icml /path/to/icml2027
uv run python -m paper.build --icml /path/to/icml2027 --check --verify
```

The publisher copies the three CSVs and the TeX definitions. Check mode compares both directories without writing. Verification runs the evaluation tests, including fitting, extension checks and agreement between the CSVs and rendered tables.
