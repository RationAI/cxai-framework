# Reproduce the ICML evaluation

Run from the root of **cxai-framework**. The first command installs the project. The second runs offline, recomputes the outputs in memory and checks the committed files.

```sh
uv sync --frozen
uv run python paper/build.py --check --verify
```

[Run experiments on a frozen model](../experiments/study.md) separately. Measurements on a sample and claims about a method have different scopes.

## What the two experiments use

1. **Component coding.** [ICE, MCD, TCAV, CRAFT and DCR](../docs/methods.md) use the same class definitions for fitting, coding and checking shared parameters. Type annotations identify the spaces. The class docstrings provide the citation and family for reporting. The [review](../src/cxai/review/specifications.py) records row numbers and flags the components we inferred. The component identifiers and native scales come from the executable fields. The other 34 configurations use [methods.csv](../src/cxai/review/methods.csv), where the identifiers and joint constraints are still entered manually. Two URLs can refer to one publication. The 39 reviewed configurations represent 36 publications. The component identifiers refer to [Python constructions](../docs/catalogue.md). A grid is marked `^`, inference `+`, a native scale `~`, and absolute value `|...|`. A slash separates operations. Blanks are unspecified. Native-only totals exclude methods that also provide a bounded version.
2. **Guarantees.** [theory.py](../src/cxai/review/theory.py) checks sufficient conditions on these contracts. For example, an affine head and decoder allow block terms. Crediting *existing* terms also requires the matching weights, offset and recovery rule. A complementary subspace matters for exact reconstruction. The inspected program does not infer a paper's intent or prove the contracts from arbitrary Python functions.

```python
from cxai import compare, guarantees, specification
from cxai.methods import ICE

print(specification("ice").source)
for key, result in compare("ice", "mcd", "cbm-logits", "crp").items():
    print(key, result.rule, result.condition, result.reason)
print(guarantees("crp"))
print(guarantees("crp", assuming="conservative"))
```

`guarantees(ICE)` concerns the reviewed family. `guarantees(fitted_ice)` checks the actual operations, including shared parameters, for recognized constructions. A dash in the paper means a condition is unmet or remains unestablished. Each conditional scenario states the extra hypothesis and any change of target or construction. In particular, taking a pre-softmax logit changes the prediction under study.

[Derived methods](../examples/cxai_demos/variants.py) use the same constructions as
`base.extend(...)` and `base.modify(...)`. The [generated comparison](../docs/methods.md)
separates a restriction on the head from an added attribution and an alternative
relevance. DCR's minimum indicator changes the reported relevance. Its prediction
still uses the original gate. Derived classes are excluded from the 39 reviewed rows.

`RescaleNativeActivation()` uses ½ + atan(score)/π, strictly increasing in exact
arithmetic. Extremely close values can coincide in floating point. A mask readout
instead changes the meaning of presence.

## From code to manuscript

- [catalogue.csv](generated/catalogue.csv) indexes spaces, Python implementations and component uses. The mathematical definitions in [catalogue.tex](catalogue.tex) are authored and checked against the registry. Some constructions are defined in the surrounding prose.
- [coding.csv](generated/coding.csv) contains the component codes and computed theorem marks. [audit.json](generated/audit.json) records the source and reasoning per method, totals and numerical examples. The [frozen review](../tests/data/coding.csv) is an independent regression target for the generator. Updating it needs an explicit scientific review.
- [results.tex](generated/results.tex) provides the catalogue tables, method rows, theoretical checks, grouped results, coverage chart and worked examples. [examples.py](examples.py) evaluates the four vehicle images, the DCR rule and the finite leakage examples. [layout.json](layout.json) supplies display labels and table annotations. Narrative interpretations, the independent recoding history and proofs remain authored.
- `--verify` checks the notebook exports, catalogue links, executable examples, theorem rules and fitting tests. With a manuscript checkout it also checks the actual LaTeX rows. Without one, tests that need manuscript prose can skip.

To regenerate after a reviewed change, omit `--check`. To sync a linked checkout, give the folder containing `main.tex` and `supplement.tex`.

```sh
uv run python scripts/build_docs.py
uv run python paper/build.py --icml ../overleaf/icml2027 --verify
uv run python paper/build.py --icml ../overleaf/icml2027 --check
(cd ../overleaf/icml2027 && latexmk -pdf -halt-on-error main.tex)
```

Only `results.tex` and `coding.csv` are copied to that checkout. Use `\cxaiData{recovery-after}` for a number or `\cxaiData{transfer}` for the table body. The linked document compiles without Python. Review the surrounding prose when a count changes.
