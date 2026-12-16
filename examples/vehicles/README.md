# Four worked vehicle methods and the numerical appendix example

[Open the four worked instances](worked_instances.ipynb) · [Method tables](../../docs/results.md)

Run from the Python repository root:

```sh
uv run cxai-vehicles --output /tmp/cxai-vehicles
uv run pytest -q
```

The manuscript checks read the sibling `../overleaf/thesis/thesis.tex`. Set `CXAI_MANUSCRIPT` to point to a different checkout.

![Four vehicle inputs, ICE coefficient masks, and extended motorcycle attribution and relevance maps](vehicles.png)

The [dataset](../cxai_demos/datasets/vehicles.py) generates the images. The [model](../cxai_demos/models/vehicles.py) supplies the decompositions and pixel propagation rule. The notebook defines the method instances and their extensions in the corresponding sections.

**Numerical appendix example.** Each input is a generated RGB image. Pixels of four distinct colors identify wheels, pedals, a helmet and a basket. Pooling within the nine cells realizes the appendix’s signal encoding. The classifier reads the part responses and the concept encoder retains the first three. Adding the basket to the helmeted bicycle changes its score pair from (3, 4) to (5, 4). Its concept representation stays (1, 2, 0.5). The figure’s relevance is the share of the total absolute motorcycle attribution. Summing the contributions recovers the decoded score vector on all four images. The RMSE of that same recovery against the original scores is 1.00. The best head on the concept representations attains 0.71. Its 3 × 3 signal grid reproduces the separate numerical appendix example. The four worked methods use the finer 9 × 9 grid.

**Original ICE.** The same images pass through a separate nonnegative spatial feature extractor followed by global average pooling and an affine head. Both logits agree with the figure on the four inputs. The nonzero cells of the basket-free fitting image x2 lie on three rays. Their normalized directions give an exact three-component NMF fit. The same dictionary is used for both selected logits. New coefficients are inferred at every cell by nonnegative least squares. The CPU solver supports independent dictionary rows, which give a unique minimizer. The displayed ICE masks use bilinear resizing, within-image min–max normalization, and a strict threshold of 0.5. The class terms use the unthresholded coefficients. Adding the intercept recovers the decoded logit. [Paper](https://doi.org/10.1609/aaai.v35i13.17389) · [Authors’ implementation](https://github.com/zhangrh93/InvertibleCE)

**Example extension.** MAX on a binary ICE mask reports occurrence. Composing that aggregator with the representation-to-mask function gives the compatible concept activation. The demo also computes MEAN to show how the same mask can report coverage. For the selected decoded logit, a cell’s signed contribution is its coefficient times the concept’s class weight divided by the number of latent cells. TR distributes that contribution equally among the pixels assigned to the cell. The sum of the pixel contributions recovers the scalar attribution. The chosen MAG activation is 1 − exp(−|attribution|), with unit scale. Allocating that relevance in proportion to absolute pixel contributions yields a bounded map whose capped sum recovers relevance. These maps use the RGB pixel grid.

**Outputs.** [results.json](results.json) contains both class scores, decisions, representations and empirical errors for the figure, both ICE class explanations, and the original and extended component inventories with scales. [maps.npz](maps.npz) contains RGB inputs, native coefficients, reconstructions, and numeric maps. For example, `numpy.load("maps.npz")["x2/ICE/Motorcycle/attribution_maps"]` has shape (72, 72, 3), with the last axis ordered wheels, pedals, helmet. The PNG shows all three ICE masks. Its attribution and relevance columns show wheels and helmet, the two concepts with nonzero motorcycle contributions across these images. Published masks and proposed spatial allocations use different alignments as specified above.

| Framework component | Executable definition |
|---|---|
| Generic types and composition | [framework.py](../../src/cxai/framework.py) |
| Method assembly and single-input explanation | [realization.py](../../src/cxai/realization.py) · [explanation.py](../../src/cxai/explanation.py) |
| NMF, GAP, MASK, MEAN, TR, MAG and aggregators | [spatial.py](../../src/cxai/catalogue/spatial.py) |
| Empirical distances and optimal recovery heads | [empirical.py](../../src/cxai/catalogue/empirical.py) |
| Published ICE | [ice.py](../../src/cxai/methods/ice.py) |
| Example extension of ICE | [constructions.py](../../src/cxai/constructions.py) |
| Activation induced by localization | [localization.py](../../src/cxai/catalogue/localization.py) |
| RGB objects and shared model decompositions | [Dataset](../cxai_demos/datasets/vehicles.py) · [Model](../cxai_demos/models/vehicles.py) |
| Numerical checks and comparison with LaTeX | [test_vehicles.py](../../tests/test_vehicles.py) · [test_manuscript.py](../../tests/test_manuscript.py) |

**TCAV.** The [TCAV example](worked_instances.ipynb#tcav) uses the shared classifier’s pooled part responses and three fixed mock separators. It reports per-image signed distances, derived presences, directional sensitivities, and the positive fraction over images of the selected vehicle class. The extension fits a minimum-norm affine decoder on a blank image and three isolated parts. It computes integrated gradients from zero separator distances and allocates presence and signed attribution on the shared 9 × 9 grid. Each tile is removed from the original image and inserted into a blank image. The second measurement captures evidence spread across several tiles of a pooling cell. In the notebook, the relevance map aggregates to decoded-score relevance. The original POS test remains available separately. [Paper](https://proceedings.mlr.press/v80/kim18d.html) · [Authors’ implementation](https://github.com/tensorflow/tcav)


**CBM logits and CRP.** The [CBM example](worked_instances.ipynb#cbm-logits) expresses the original classifier using four named part logits. The logits are an invertible affine encoding of occupied-cell counts, with fixed mock parameters. The [CRP example](worked_instances.ipynb#crp) uses the exact spatial features and head explained by ICE. It conditions on individual channels, including the mixed channel. For this extractor the backward rules distribute mass by each part’s forward contribution, split max-pooling ties equally and share a pixel detector’s mass across its RGB coordinates. The displayed pixel total is independent of the split within the pixel.
