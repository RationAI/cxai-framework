# A framework for concept-based explanations

Fit a concept-based explanation to a PyTorch model, inspect the components it supplies, and reuse those components in your own method. The library separates the model's original prediction, the prediction induced by a concept representation, and the score recovered from its attributions.

**[Start the meeting presentation](docs/meeting.html)** · [Presenter guide](docs/meeting-notes.md) · [PDF slides](docs/meeting.pdf). Open the downloaded HTML in a browser. Advance from slide 9 to start the eight Kandinsky examples. Press Escape to return to the conclusion.

**[Open the demo separately](docs/demo.html)** to compare image and text explanations. Choose a dataset, model, method and input. **Show evidence** separates the selected method’s numerical output from the inputs and replies of individual agent calls. All examples work offline. The [same reader and writer instructions](src/cxai/agent.py) apply across datasets, models and methods.

For longer walkthroughs, see the [color intervention](docs/talk.html) and the [14-example tour](docs/presentation.html).

In the [published Kandinsky examples](docs/presentation.html#slide=9), hide objects and see whether the NSFR model changes its answer. Compare which pairs suffice with how much credit each object gets.

The [full explorer](docs/index.html) covers 39 methods, including language examples. See [the guide](docs/verbalization.md) for additional examples and live local calls.

## Installation

```sh
git clone https://github.com/RationAI/cxai-framework.git
cd cxai-framework
uv sync
```

Select the project's `.venv` kernel in VS Code, or run `uv run python -m jupyterlab examples/compose.ipynb`.

## Start here

- [Build an explanation](examples/compose.ipynb) trains a small classifier on handwritten digits. Fit ICE, MCD and TCAV, build a PCA explanation, and change how a concept mask is read.
- [Edit the examples](examples/review.ipynb) runs the explorer’s examples in Python. Rebuild the offline page with `uv run python scripts/build_explorer.py`.

## Fit, compose and evaluate

```python
from cxai import Realization, evaluate, explain, guarantees
from cxai.catalogue import fit_pca, magnitude, spatial_mean
from cxai.constructions import AffineAttribution, FromLocalization
from cxai.methods import ICE
from cxai_demos.training import train_digits

run = train_digits(target=3)
ice = ICE.fit(run.model, run.target_images, k=3)
coverage = ice.extend(
    activation=FromLocalization(spatial_mean, size=(8, 8)),
    relevance=magnitude,
    localize=True,
)
print(explain(coverage, run.test[0])["c"])

pca = Realization(
    model=run.model,
    autoencoder=fit_pca(run.model.latent(run.target_images), k=3),
    attribution=AffineAttribution(),
)
for method in (ice, pca):
    print(method.components().keys())
    print(guarantees(method))
    print(evaluate(method, run.test))
```

[Library guide](docs/library.md) · [Experiments](experiments/README.md) · [Catalogue](docs/catalogue.md) · [Method tables](docs/results.md)

## Worked examples

[Vehicle classification](examples/vehicles/worked_instances.ipynb) · [Next-token prediction](examples/text/worked_instances.ipynb) · [Graph classification](examples/graphs/worked_instances.ipynb)

The explorer combines fixed toy examples with a trained shape classifier and a pretrained image model. The training API currently covers ICE, MCD, TCAV, PCA and a sparse autoencoder. The explorer's optional extensions include additional demonstration choices beyond the paper's constructions.

Run `uv run cxai-run mcd` to print one example or add `--extended` for its extension. Run `uv run pytest -q` for the tests and `uv run python scripts/build_docs.py` to refresh the generated tables and exported notebook configurations.
