# A framework for concept-based explanations

Fit a concept-based explanation to a PyTorch model, inspect the components it supplies, and reuse those components in your own method. The library separates the model's original prediction, the prediction induced by a concept representation, and the score recovered from its attributions.

[Documentation](https://raw.githack.com/RationAI/cxai-framework/refs/heads/gh-pages/index.html) · [Methods](https://raw.githack.com/RationAI/cxai-framework/refs/heads/gh-pages/methods.html) · [Guarantees](paper/generated/guarantees.csv) · [Worked examples](examples)

## Installation

```sh
git clone https://github.com/RationAI/cxai-framework.git
cd cxai-framework
uv sync
```

Select the project's `.venv` kernel in VS Code, or run `uv run python -m jupyterlab examples/compose.ipynb`.

## Fit, compose and evaluate

Run `uv run python examples/fit_digits.py` for a complete [ICE and MCD comparison](examples/fit_digits.py).
It trains a small classifier locally, fits both explanations to the logit for 3
and evaluates score recovery on held-out digits. The dataset ships with scikit-learn.

```python
from cxai import Realization, evaluate, exact_original_recovery
from cxai.components import fit_pca, spatial_mean
from cxai.extensions.recipes import AffineAttribution, FromLocalization
from cxai.methods import ICE
from cxai_demos.training import train_digits

run = train_digits(target=3)
ice = ICE.fit(run.model, run.target_images, k=3)
coverage = ice.extend(FromLocalization(spatial_mean, size=(8, 8)))
print(coverage.presences(run.test[0]))

pca = Realization(
    model=run.model,
    autoencoder=fit_pca(run.model.latent(run.target_images), k=3),
    recipes=(AffineAttribution(),),
)
for method in (ice, pca):
    print(method.components().keys())
    print("Original score recovery", exact_original_recovery(method).value)
    print(evaluate(method, run.test))
```

## Examples

- [Build an explanation](examples/compose.ipynb) trains a small classifier on handwritten digits. Fit ICE, MCD and TCAV, build a PCA explanation, and change how a concept mask is read.
- [Edit the examples](examples/review.ipynb) runs the explorer’s examples in Python.
- [End-user explanations](src/cxai/agents) separates concept naming, observation, reading, writing and score recovery. Run the [text example](examples/cxai_demos/end_user.py) with `uv run python -m cxai_demos.end_user`.

[Vehicle classification](examples/vehicles/worked_instances.ipynb) · [Next-token prediction](examples/text/worked_instances.ipynb) · [Graph classification](examples/graphs/worked_instances.ipynb)

## Experiments and paper tables

The fitting API covers ICE, MCD, TCAV, CRAFT, PCA and sparse autoencoders.

```sh
uv run python -m paper.build --check --verify
uv run cxai-study --digits --ice-presence mean --check-maps --output build/digits
```

[Explore the evaluation notebook](paper/evaluation.ipynb). Compare [all 39 method classes and their guarantees](paper/generated/guarantees.csv). [Reproduce the ICML tables](paper/README.md) from executable method declarations and theorem checks. [Run your own experiment](experiments/study.md) on photographs or a custom model, save the fitted components and export per-input measurements and LaTeX tables. Use a fresh output directory for each run.

Run `uv run cxai-run mcd` to print one example or add `--extended` for its extension. Run `uv run pytest -q` for the tests.

## Documentation

MkDocs and mkdocstrings render the [guide](docs/reference/index.md) and the Python API.
Build the static site in `site/` or preview it locally.

~~~sh
uv run --group docs mkdocs build --strict
uv run --group docs mkdocs serve
~~~

## Interactive demo

**[View the presentation](https://raw.githack.com/RationAI/cxai-framework/refs/heads/demo/agent-explanations/docs/index.html) · [Jump to the demo](https://raw.githack.com/RationAI/cxai-framework/refs/heads/demo/agent-explanations/docs/index.html#tour/1)**

On your first visit, choose **Open the page** if the host shows an external content notice. The tour has 23 examples. Use the menu at the bottom to jump between datasets. **Why this example?** explains what to look for and links related examples.

Compare [ICE and MCD on the same zebra](https://raw.githack.com/RationAI/cxai-framework/refs/heads/demo/agent-explanations/docs/index.html#demo/imagenet/resnet50/ice/0), [two classifiers that misidentify a bird](https://raw.githack.com/RationAI/cxai-framework/refs/heads/demo/agent-explanations/docs/index.html#demo/cub/lf_cbm/terms/53), or [different GPT-2 layers on the same passage](https://raw.githack.com/RationAI/cxai-framework/refs/heads/demo/agent-explanations/docs/index.html#demo/language/gpt2/7/0). Open **Show evidence → Explanation steps** to inspect the reference examples, prompts and replies. The online gallery replays recorded predictions and agent calls.

**[Run pretrained models locally](docs/live-inference.md)** to upload photographs or edit a text prefix. Compare ICE, MCD, CRAFT and CRP for a selected ImageNet logit, inspect a named concept bottleneck, or switch between 13 residual autoencoders on GPT-2.

Rebuild the demo with `uv run python scripts/meeting.py`. Some demo extensions go beyond the paper.
