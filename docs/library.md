# Composing explanations

A **method** describes a family of realizations. A call to `fit` chooses parameters from data and returns one **realization**. It can supply only some components. For instance, a bank of TCAV probes need not decode the original features. Missing quantities are omitted from `explain` and `evaluate`.

An existing fit can also be supplied directly. For example, `ICE.fit(model, images, k=3)` learns a dictionary. Given its rows `U`, `ICE(model.h, model.g, dictionary=U)` constructs the same kind of realization. You can compare extensions by keeping both return values. For example, `occurrence = ice.extend(activation=FromLocalization(spatial_max, size=(8, 8)))` leaves `ice` unchanged.

## Select a prediction

A `Decomposition(h, g)` acts on one input at a time. The latent state is `z = h(x)` and the prediction is `g(z)`. For the image methods, use one logit following global average pooling (GAP). With a torchvision ResNet in evaluation mode, select the last convolutional stage.

```python
from cxai import decompose
model = decompose(resnet.eval(), layer="layer4", target=42)
```

For another CNN, pass `decompose(features.eval(), classifier=linear, target=42)`. This assumes the complete head is spatial averaging followed by that linear layer. The adapter takes one preprocessed CHW tensor and returns HWC features. It copies the selected classifier row and shares the feature extractor. Keep the network fixed. Check that the selected logit agrees with the full forward pass before fitting.

For language models, `token_model(hidden, unembedding, target=token_id)` takes an unpadded prefix. Supply the actual hidden states immediately before a linear vocabulary layer, including any final normalization. It retains all token states and reads the last position. Earlier layers require their own head with the remaining computation.

## Fit reusable components

| Construction | Fitting convention |
|---|---|
| `ICE.fit(model, examples, k=3)` | Fit nonnegative matrix factorization to the pooled collection of cell vectors from a chosen class. Solve nonnegative least squares per new cell. The CPU solver requires independent dictionary rows. |
| `MCD.fit(model, examples, k=3, rank=1)` | Sample up to 512 nonzero cells, use orthogonal matching pursuit for sparse self-expression, cluster the symmetric affinity, and fit principal axes within clusters. Independent bases give k subspaces plus a residual block. |
| `TCAV.fit(model, examples, labels)` | Fit standardized logistic separators and express their normals in the original flattened state coordinates. Supply one binary column per concept with both classes present. A fit gives one comparison set. Repeat on separate comparison sets for a statistical analysis. |
| `fit_pca(states, k)` | Center states and retain k principal directions. The mean is part of the decoder. |
| `fit_sparse_autoencoder(states, k)` | Fit a rectified linear encoder and affine decoder by full-batch Adam with unit decoder rows and an L1 penalty on activations. |

The fitting routines are implementations of the mathematical constructions. Hyperparameters and numerical choices need not match a particular author's training pipeline. The fitting helpers concatenate positions in memory. Use representative training subsets for large models. MCD's cell limit bounds the affinity matrix.

## Choose components independently

```python
from cxai import Realization
from cxai.catalogue import fit_nmf, magnitude, spatial_max
from cxai.constructions import AffineAttribution, FromLocalization, Mask

dictionary = fit_nmf(model.latent(fit), k=3)
method = Realization(
    model=model,
    autoencoder=dictionary,
    localization=Mask(size=(8, 8)),
    activation=FromLocalization(spatial_max),
    attribution=AffineAttribution(),
    relevance=magnitude,
)
```

Use the **input** grid for the mask. A fitted dictionary supplies `k`, `encode`, `decode` and `probe(z, i)`. Its last axis indexes concepts. One block can contain a scalar, a spatial field, a token sequence or a field of vectors. For non-tensor products use the indexed operations `pi(z, i)`, `sigma(v, i)` and your own `collect` and `split` functions with `k` specified explicitly.

- `activation` reads one block into a scalar in [0, 1]. `localization` displays that block as a bounded field. `FromLocalization` composes the display with a chosen aggregator. ICE requires the fixed grid size when extending its existing mask. MCD's original display depends on the full state and cannot generally be used this way.
- `attribution` maps the full representation to per-concept terms. `AffineAttribution()` supplies the terms and recovery for recognized affine compositions, including the decoder offset. For a different rule pass a callable or `Occlusion(reference=0.)` and provide `recovery` separately. The user must ensure all intervened states are valid.
- `relevance` reads the attribution vector into bounded importances. An independent input-level rule can instead be supplied as `r`. With ICE, `localize=True` distributes cell contributions across pixels. Relevance is split in proportion to absolute pixel contributions. A zero attribution field needs zero relevance.
- `extend(...)` returns a new realization sharing fitted parameters. A native score and an added bounded readout can coexist. Each new bounded readout defines its own interpretation of presence.
- Use `components()` to retrieve the active callables and `inventory()` to inspect their catalogue definitions and scales.

## Read the result

Import `explain`, `evaluate` and `guarantees` from `cxai`. Use `method.attributions(x)` for just the attributions. Use `explain(method, x)` to collect everything available for the same input.

| Key in `explain(method, x)` | Meaning |
|---|---|
| `z`, `f` | Latent state and original prediction |
| `C`, `reconstructed`, `f_A` | Joint representation, reconstructed state and induced prediction |
| `native_scores`, `c` | Native activation scores and bounded presences |
| `phi`, `recovered` | Attributions and the prediction read from those terms |
| `native_relevance`, `r` | Native importance scores and bounded relevances |
| `native_maps`, `concept_maps` | Native and bounded concept displays |
| `attribution_maps`, `relevance_maps` | Spatial or token-level explanations |

## Separate guarantees from observations

`guarantees(method)` checks sufficient structural conditions in the supported constructions, assuming the supplied components satisfy their contracts. It reports **guaranteed** in exact arithmetic, **unknown** when the rule is unrecognized or additional assumptions are needed, and **unavailable** when a required component is absent. Arbitrary user code cannot be certified by numerical tests.

`evaluate(method, inputs)` measures empirical root mean squared Euclidean errors, weighting each object equally. RE compares latent states and reconstructions. FE compares original and induced predictions. ARE_f and ARE_f_A compare the fixed recovery with each prediction. When a scalar recovery is compared with a vector prediction, pass `output_index=i` to `evaluate`. This selects coordinate `i` for both attribution errors. Fidelity still uses the full output. A small sample error cannot certify an identity on every input.

For a custom distance on functions, use `attribution_recovery_error(method, distance)`. Pass `induced=True` to compare recovery with the induced prediction.

`cxai.completeness(C, c, f)` computes the optimal empirical squared-loss readout for each distinct representation and presence vector. It reports RCE, PCE and, for binary targets, conditional mutual information in bits. Supply equally many fixed-size rows. Distinct continuous rows can identify every sample and yield a vacuous zero training error. Use independent evaluation data for learned readouts and report their hypothesis class separately.
