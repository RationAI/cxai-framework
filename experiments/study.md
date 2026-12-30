# Compare fitted explanations on one score

Use a fresh output folder per run. Start with the digits study to check installation and file formats.

```sh
uv sync --frozen
uv run cxai-study --digits --ice-presence mean --check-maps --output build/digits
uv run cxai-study --digits --ice-presence max --check-maps --reuse build/digits --output build/digits-max
```

This trains a small CNN on 80% of the digits with seed 13 and explains logit 3. Within the classifier training split, 25% are reserved for optional readout calibration. Fit concept dictionaries on the target class in the rest. Evaluate the same scalar output on all 360 held-out inputs. Replay trains the same seeded classifier and reattaches the saved explanation parameters. You can compare two ICE readouts while holding the dictionary fixed.

## ResNet-50 photographs

Use an environment with PyTorch and compatible torchvision. On the tested Linux CPU setup, after `uv sync --frozen` run

```sh
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torchvision==0.29.2
```

Put target-class images in `photos/fit/` and independent evaluation images in `photos/test/`. An optional `photos/calibration/` contains separate readout training images when using `--ice-presence`. Recursion is supported. Input hashes detect duplicates after V1 preprocessing. Split by subject or source before running to prevent near duplicates crossing splits. Choose the logit, population, seeds, ranks and hyperparameters before evaluating.

```sh
uv run --no-sync cxai-study --directory photos --target 340 --k 3 --rank 1 \
    --methods ice mcd pca sae --ice-presence mean --check-maps --output build/zebra
```

The example targets ImageNet index 340 (zebra). Weights default to torchvision ResNet-50 IMAGENET1K_V1. For offline use add `--weights path/to/resnet50-0676ba61.pth`. The classifier stays fixed. The same layer4 representation and class head are used for each method. The test target never changes to the winning class. Repeat for each desired target with its own fitting images and output folder.

Keep `--k` fixed across methods to match the number of learned blocks. MCD has an additional complement, uses `--rank` directions per subspace and samples at most 240 nonzero cells for clustering here. The other methods use all positions. The fitters concatenate training features in memory. Start with a manageable class-specific subset. These are implementations of the catalogue constructions with explicit fitting conventions.

## What to inspect

- `manifest.json` records scope, split IDs, seed, recipe arguments, package versions and tolerance. `images.csv` links the photo IDs to paths. Archive the code revision, frozen model and preprocessing with the output. `--reuse DIR` checks the recorded fitting scope, training IDs, annotations, crops, seed and recipe arguments. Give a new output folder.
- Each `.pt` stores fitted components. Each per-method CSV records the reference score, the decomposed score f, the induced score f_A, the recovered score and errors when defined. Scalar terms have zero-based indices. MCD also reports the result of removing only the residual term, keeping the offset.
- `summary.csv` reports root mean squared errors with equal weight per example. RE uses the Euclidean norm of the entire state. FE compares f and f_A. ARE_f and ARE_f_A compare the same recovery with each. On a pooled linear head, FE is bounded by the norm of the selected weight vector divided by the square root of the cell count, times RE. The runner also checks the attribution triangle inequality. Bound columns aggregate the pointwise upper bounds by RMS.
- `summary.json` adds structural certificates and numerical deviations. `--check-maps` compares supplied map/readout pairs and attribution-to-relevance rules. Empty checks indicate missing pairs. The command exits with an error for a mismatched model, undefined requested map, or numerical violations above `--tolerance` (absolute, default 0.0001). Check `above_tolerance` in Python. A small deviation verifies the run only.
- `summary.tex` contains a tabular environment for the four main errors. Missing quantities use a dash. Keep empirical tables separate from the [method-level guarantees](../paper/README.md).
- ICE `mean` and `max` read coverage and occurrence from a mask. `native` applies a strictly increasing rescaling to the original mean coefficient. With calibration data, separate standardized ridge regressions predict f from representations and presences on held-out examples. Report these as **fitted readout errors**. They do not establish population RCE, PCE or leakage.

## Bring a model

```python
from cxai import Scope, decompose, fit, save_fit, load_fit
from cxai.study import run_study

# net is a frozen torchvision ResNet. Each mapping holds one preprocessed CHW
# image per stable ID. The checkpoint identifier must include the model version.
net.eval()
target = 340
scope = Scope("resnet50-v1", "layer4", str(target))
model = decompose(net, layer=scope.layer, target=target)
ice = fit("ice", model, train.values(), k=3, seed=13)
save_fit(ice, "ice.pt", scope=scope)
ice = load_fit("ice.pt", model, scope=scope, expected="ice")

results = run_study(
    model, scope=scope, predict=lambda x: net(x[None])[0, target],
    train=train, test=test, recipes={"ice": {"k": 3}, "mcd": {"k": 3, "rank": 1}},
    output="build/comparison", seed=13,
)
```

For custom models, `scope` and stable IDs are caller declarations. Include the checkpoint digest, preprocessing version and exact output in them. The runner checks the decomposition against your independent `predict` on every test item. Use `measure(method, test.items(), predict=...)` from `cxai.study` to evaluate an existing realization. `load_fit` accepts a device and loads only parameters. Reapply extensions after loading.

The Python runner also accepts these recipes.

- `"tcav": {}` takes `annotations={train_id: [0, 1, ...]}` with positives and negatives in each column. It reports fractions of positive directional sensitivities over the supplied evaluation cohort. Use an appropriate class cohort and repeated comparison sets for inference.
- `"craft": {"k": 3}` takes `crops={crop_id: preprocessed_crop}` from training images. CRAFT pools crop features before fitting NMF. Its Sobol sensitivity does not specify a signed attribution recovery.
- `"residual-sae": {"k": 32, "steps": 300}` fits a rectified sparse dictionary at a supplied token-state cut. Pass one unpadded prefix per input and a scalar next-token score. `"sae"` and `"pca"` compose dictionaries with affine attribution and need a recognized affine head. See [model adapters](../docs/library.md).
