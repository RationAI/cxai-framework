# A framework for concept-based explanations

This repository accompanies the paper’s mathematical framework for concept-based explanations. It shows how a configured method extracts concept representations from a model, reads their presence, and, where supported, attributes a prediction to concepts and localizes the explanation in the input.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run the following commands.

```sh
git clone https://github.com/RationAI/cxai-framework.git
cd cxai-framework
uv sync
```

## Method explorer

[Open the review notebook](examples/review.ipynb) for eight worked examples on images, text and graphs. Then choose any of the 39 variants to compare its published components and explanations with the extension.

In VS Code, select the project’s `.venv` as the notebook kernel. To open it in JupyterLab, run `uv run python -m jupyterlab examples/review.ipynb`.

## Worked notebooks by domain

These notebooks walk through individual methods and the models they explain.

- [Images · Vehicle classification](examples/vehicles/worked_instances.ipynb) — Compare CBM logits, TCAV, ICE and CRP on four images. ICE and CRP read the same 9 × 9 feature grid. Adding a basket changes the bicycle score while ICE assigns the same concept contributions.
- [Text · Next-token prediction](examples/text/worked_instances.ipynb) — Compare generative CB-LLM and AxBench DiM. Change *into* to *from* and see why the score for *cup* changes even though the final named concept responses agree.
- [Graphs · Node classification](examples/graphs/worked_instances.ipynb) — Explore GCExplainer on a small graph. Two nodes belong to the same concept cluster but receive different scores from their neighbors’ messages.

## Repository guide

- The [framework](src/cxai/framework.py) defines the mathematical objects and their types. The [catalogue](docs/catalogue.md) links individual constructions to their implementations.
- The [variants](src/cxai/variants) specify the components supplied by published methods. The [extensions](src/cxai/extensions) implement additions proposed in the paper. The [method tables](docs/results.md) compare them side by side.
- The [datasets](src/cxai/datasets) supply the notebook inputs. The [models](src/cxai/models) define the predictors and their decompositions.

Run `uv run pytest -q` for the numerical and manuscript checks. After editing a notebook’s method configuration, run `uv run python scripts/build_docs.py` to refresh its Python export and the reference documents.

## Command-line examples

To inspect the numerical outputs for a published method and its extension:

```sh
uv run cxai-run mcd
uv run cxai-run mcd --extended
uv run cxai-run --help
```

To regenerate the four panels of Figure 1.2 using the notebook’s ICE configuration, run `uv run python scripts/render_ice_helmet.py build/ice-helmet`.

The [method tables](docs/results.md) link the component inventory to the paper, implementation and catalogue. The vehicle extensions test each tile of a 9 × 9 grid by removal from the image and insertion into a blank reference. To distribute a nonzero value, at least one tile must supply a positive detector response or an absolute attribution change, respectively. The worked configurations choose inputs satisfying that condition. A different input can expose where the construction is undefined.
