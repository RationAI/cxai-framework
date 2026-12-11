# A framework for concept-based explanations

This repository accompanies the paper’s mathematical framework for concept-based explanations. It shows how a configured method extracts concept representations from a model, reads their presence, and, where supported, attributes a prediction to concepts and localizes the explanation in the input.

## Worked notebooks

Each notebook uses a small, fixed model. Run the cells to inspect a prediction and its explanation. Where an extension is available, you can switch it on to see what it adds to the published method.

- [Images · Vehicle classification](examples/vehicles/worked_instances.ipynb) — Compare CBM logits, TCAV, ICE and CRP on four images. Adding a basket changes the bicycle score while ICE assigns the same concept contributions.
- [Text · Next-token prediction](examples/text/worked_instances.ipynb) — Compare generative CB-LLM and AxBench DiM. Change *into* to *from* and see why the score for *cup* changes even though the final named concept responses agree.
- [Graphs · Node classification](examples/graphs/worked_instances.ipynb) — Explore GCExplainer on a small graph. Two nodes belong to the same concept cluster but receive different scores from their neighbors’ messages.

## Repository guide

- The [framework](src/cxai/framework.py) defines the mathematical objects and their types. The [catalogue](docs/catalogue.md) links individual constructions to their implementations.
- The [variants](src/cxai/variants) specify the components supplied by published methods. The [extensions](src/cxai/extensions) implement additions proposed in the paper. The [method tables](docs/results.md) compare them side by side.
- The [datasets](src/cxai/datasets) supply the notebook inputs. The [models](src/cxai/models) define the predictors and their decompositions.

## Run locally

From the repository root, with Python 3.10 or later, install the notebook dependencies and open the examples directory.

```sh
python -m pip install -e '.[notebook,test]'
python -m jupyterlab examples
```

Run `python -m pytest -q tests/test_all_variants.py` to execute every [registered variant](examples/cxai_demos/index.py) on a sample, including each available extension. The returned explanation exposes prediction targets through `explanation.targets`. Run `python -m pytest -q` for all numerical and manuscript checks. After editing a notebook’s method configuration, run `python scripts/build_docs.py` to refresh its Python export and the reference documents.

## Run any reviewed variant

The [variant explorer](examples/review.ipynb) runs all 39 configurations. Choose a method ID to compare its published components with its Appendix C extension on the same input. The fixtures supply small models and fixed parameters in place of paper checkpoints. They exercise inference, attribution and localization. Paper accuracy and training experiments are outside their scope.

The same selection is available from the terminal after installation.

```sh
cxai-run mcd
cxai-run mcd --extended
cxai-run --help
```

The [method tables](docs/results.md) link the component inventory to the paper, implementation and catalogue. A replacement-based localization requires a region whose replacement changes the detector or attribution whenever the value to distribute is nonzero. The worked configurations choose inputs satisfying that condition. A different input can expose where the construction is undefined.
