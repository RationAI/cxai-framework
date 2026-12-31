# Composing explanations

A **method** describes a family of realizations. A call to `fit` chooses parameters from data and returns one **realization**. It can supply only some components. For instance, a bank of TCAV probes need not decode the original features. `evaluate` only measures errors for available quantities.

[Realization](api.md#cxai.Realization) holds the fitted model and its components.
A method class may offer its own fitting procedure. For example, both
`ICE(Layer(h), g, NMF(U))` and `ICE.fit(model, images, k=4)` return an ICE
realization. The first uses supplied parameters. The second learns the dictionary.
TCAV fitting also needs labels, and DCR takes a fitted rule. The base class imposes
no fitting signature.

Each component is a field. For example, ICE exposes a mean coefficient as
`sigma_native` and leaves `sigma` unspecified. An extension can add a bounded
activation without losing the native score.

```python
from cxai import Decomposition, Realization

base = Realization(model=Decomposition(tuple, sum), k=2, E=tuple)
positive = base.extend(sigma=lambda v, i: float(v > 0))
assert base.sigma is None
assert positive.presences((0.25, -0.5)) == (1.0, 0.0)
```

A direct call to `extend` accepts missing fields by name. It rejects overwrites.
Use `modify` to replace an existing bounded `sigma` or `r`. Both calls return a
fresh realization. The underlying fitted parameters are shared, so keep them fixed.

## Read a method definition

[ICE](methods.md#cxai.methods.ICE) uses the same class fields for construction,
review and documentation. Each `Parameter` declares a constructor
argument. The class uses these arguments symbolically. Instantiation binds them
to the supplied objects. For example, `ReferenceSum(g.bias)` uses the bias of
the supplied head. `OnInputs` supplies the arguments that depend on the input.

```python
from cxai.components import Layer, NMF
from cxai.methods import ICE

ice = ICE(Layer(h), g, NMF(U))  # h is a callable, g is a GAP head, U is a tensor
```

A realization specifies either a joint encoder `E` or individual probes `pi`.
For ICE, `ice.E_i(z, i)` selects `ice.E(z)[..., i]`. For TCAV, the joint
representation stacks the probe outputs. Both support `C_i(x, i)`, which
first computes the latent state.

The ICE attribution uses `dictionary.U` and `g`, and the recovery
rule adds `g.bias`. That shared reference is what lets us check the class before
fitting. A second, independently chosen dictionary would invalidate the general
conclusion even if the two happened to agree in one experiment.

```python
from cxai import Guarantee, exact_induced_recovery, exact_original_recovery
from cxai.methods import ICE

assert ICE.E.owner is ICE.D.owner is ICE.dictionary
assert exact_induced_recovery(ICE) is Guarantee.GUARANTEED
assert exact_original_recovery(ICE) is Guarantee.UNKNOWN
```

To define a method, subclass `Method`. Declare the spaces and components as class attributes.
Pass fitted parameters by name to `super().__init__`. A fitting procedure is optional. For a single fitted object, the ordinary
`Realization(...)` constructor works without any declarations.

## Change a fitted realization or define a reusable method

See [Methods](methods.md) for the declarations and [Extensions](extensions.md) for reusable operations. Here is how to add mask coverage on a
fixed 72 × 72 input grid.

```python
from cxai.components import spatial_mean
from cxai.components.localization import ActivationFromLocalization
from cxai.extensions.recipes import FromLocalization, Mask
from cxai.methods import ICE

coverage = FromLocalization(spatial_mean, size=(72, 72))
ice = ICE.fit(model, images, k=4)
direct = ice.extend(coverage)

# Inspect the same construction one field at a time.
fields = coverage.bind(ice)
explicit = ice.extend(sigma=fields["sigma"], alpha=fields["alpha"])

class ICECoverage(ICE):
    alpha = spatial_mean
    sigma = ActivationFromLocalization(Mask((72, 72)), alpha)

named = ICECoverage.from_realization(ice)
```

All three share the original dictionary. `ICECoverage.fit(model, images, k=4)` fits a new one.
The mask mean and the native coefficient mean can differ. The two remain accessible as
`presences(x)` and `native_scores(x)`. A readout requiring alignment applies only on
the specified grid.

- **Restrict** a free prediction head with `g = Parameter(AffineHead)`. The class rejects incompatible heads.
- **Extend** with `.extend(first, second)` or assign missing fields on a subclass. Each construction can use the outputs of the preceding ones.
- **Modify** with `.modify(change)` or override `sigma` or `r` in a subclass. The original prediction remains fixed. For DCR the gate still enters the score. The original realization retains its gate readout.

Direct changes yield a general `Realization`. Subclasses produce named instances.
Use `from_realization` on a fitted ancestor. A subclass inherits unchanged fields and binds its own declarations in order. Save base parameters and reapply the choices on load.

```python
from cxai import Parameter, exact_induced_recovery, exact_original_recovery
from cxai.components import AffineHead, ReferenceSum
from cxai.extensions.recipes import AffineAttribution, AffineTerms
from cxai.methods import CRAFT

class AffineCRAFT(CRAFT):
    g = Parameter(AffineHead)

class AttributedCRAFT(AffineCRAFT):
    phi = AffineTerms(AffineCRAFT.g, CRAFT.D)
    rho = ReferenceSum(AffineCRAFT.g.bias)

craft = CRAFT.fit(model, crops, k=4)
attributed = craft.extend(AffineAttribution())
print(exact_induced_recovery(CRAFT).value)  # unavailable
print(exact_induced_recovery(AffineCRAFT).value)  # unavailable
print(exact_induced_recovery(AttributedCRAFT).value)  # guaranteed
print(exact_original_recovery(attributed).value)  # unknown
```

The fitting helper uses an affine head. The more general CRAFT constructor accepts a
nonlinear head too. The original logit can still differ from the induced logit when
the dictionary loses information. DCR takes a fitted embedding extractor and class
rule directly.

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
| `CRAFT.fit(model, crops, k=3)` | Fit a nonnegative dictionary on pooled crop features. Prepare crops on the training split only. |
| `fit_pca(states, k)` | Center states and retain k principal directions. The mean is part of the decoder. |
| `fit_sparse_autoencoder(states, k)` | Fit a rectified linear encoder and affine decoder by full-batch Adam with unit decoder rows and an L1 penalty on activations. |
| `ResidualSAE.fit(model, sequences, k=32)` | Learn a dictionary on the token states of a frozen language model. |

To reuse an ICE dictionary, call `save_fit(ice, path, scope=scope)` and
`load_fit(ICE, path, model, scope=scope)`. Use the same frozen model and
`Scope(model_name, layer_name, target_name)`. Reapply any extensions after loading.

The fitting routines are implementations of the mathematical constructions. Hyperparameters and numerical choices need not match a particular author's training pipeline. The fitting helpers concatenate positions in memory. Use representative training subsets for large models. MCD's cell limit bounds the affinity matrix.

## Choose components independently

```python
from cxai import Realization
from cxai.components import fit_nmf, magnitude, spatial_max
from cxai.extensions.recipes import (
    AffineAttribution, BlockMap, FromLocalization, Mask, RelevanceFromAttribution,
)

dictionary = fit_nmf(model.latent(fit), k=3)
method = Realization(
    model=model,
    autoencoder=dictionary,
    recipes=(
        BlockMap(Mask(size=(8, 8))),
        FromLocalization(spatial_max),
        AffineAttribution(),
        RelevanceFromAttribution(magnitude),
    ),
)
```

Use the **input** grid for the mask. A fitted dictionary supplies `k`, `encode` and `decode`. Its last axis indexes concepts. One block can contain a scalar, a spatial field, a token sequence or a field of vectors. In paper notation `method.E_i(z, i)` selects the component encoder, `method.C_i(x, i)` evaluates it after the feature extractor, and `method.representations(x)` returns the joint representation. Python indices begin at zero. For non-tensor products use the indexed operations `pi(z, i)`, `sigma(v, i)` and your own `collect` and `split` functions with `k` specified explicitly.

- `sigma` reads one block into a scalar in [0, 1]. `BlockMap` displays that block as a bounded field. `FromLocalization` composes the display with a chosen aggregator. ICE requires the fixed grid size when extending its existing mask. MCD's original display depends on the full state and cannot generally be used this way.
- `phi` maps the full representation to per-concept terms. `AffineAttribution()` supplies the terms and recovery for recognized affine compositions, including the decoder offset. For a different rule pass `phi` and `rho` as callables. The user must ensure all intervened states are valid.
- `tau` reads the attribution vector into bounded importances. An independent input-level rule can instead be supplied as `r`. With ICE, `CellContributions()` distributes cell contributions across pixels. `PixelRelevance()` splits relevance in proportion to absolute pixel contributions. A zero attribution field needs zero relevance.
- `extend(...)` returns a new realization sharing fitted parameters. A native score and an added bounded readout can coexist. Each new bounded readout defines its own interpretation of presence.
- Use `components()` to retrieve the active callables.

## Read the result

Call the realization directly for each quantity you need.

| Method on a realization | Meaning |
|---|---|
| `latent(x)`, `predict(x)` | Latent state and original prediction |
| `representations(x)`, `reconstruct(x)`, `induced_predict(x)` | Joint representation, reconstructed state and induced prediction |
| `native_scores(x)`, `presences(x)` | Native activation scores and bounded presences |
| `attributions(x)`, `recover_from_attributions(x)` | Attributions and the prediction read from those terms |
| `native_relevance(x)`, `relevances(x)` | Native importance scores and bounded relevances |
| `native_maps(x)`, `concept_localizations(x)` | Native and bounded concept displays |
| `attribution_localization(x)`, `relevance_localization(x)` | Spatial or token-level explanations |

## Separate guarantees from observations

Each structural check accepts a method class or a fitted realization.
For example, `exact_reconstruction(MCD)` checks the class declaration.
`exact_reconstruction(mcd)` checks the encoder and decoder bound to that instance.

| Check | Identity in exact arithmetic |
|---|---|
| `exact_reconstruction` | `D(E(z)) = z` |
| `exact_induced_recovery` | `ρ(Φ(v)) = g(D(v))` |
| `exact_original_recovery` | `ρ(Φ(E(h(x)))) = f(x)` |

Compare the result explicitly with `Guarantee.GUARANTEED` (proved under the component contracts),
`Guarantee.UNKNOWN` (no proof found), or `Guarantee.UNAVAILABLE` (a required component is absent).
In a boolean check, only a proved guarantee passes. For a conditional result, check the restricted or extended class itself.

`evaluate(method, inputs)` measures empirical root mean squared Euclidean errors, weighting each object equally. RE compares latent states and reconstructions. FE compares original and induced predictions. ARE_f and ARE_f_A compare the fixed recovery with each prediction. When a scalar recovery is compared with a vector prediction, pass `output_index=i` to `evaluate`. This selects coordinate `i` for both attribution errors. FE still uses the full output. FE_target uses the selected coordinate. A small sample error cannot certify an identity on every input.

For a custom distance on functions, use `attribution_recovery_error(method, distance)`. Pass `induced=True` to compare recovery with the induced prediction.

`cxai.completeness(C, c, f)` computes the optimal empirical squared-loss readout for each distinct representation and presence vector. It reports RCE, PCE and empirical conditional mutual information in bits. Each distinct score is a separate outcome. Only for binary targets does equality of these errors imply zero leakage in general. Supply equally many fixed-size rows. Distinct continuous rows can identify every sample and yield a vacuous zero training error. Use independent evaluation data for learned readouts and report their hypothesis class separately.


Use `cxai.localization_errors(method, inputs)` to check the available readouts on their maps and the relevance rule on the attributions. It reports maximum absolute errors, checked counts and undefined maps. `cxai.heldout_recovery(method, calibration, test)` fits and compares two standardized ridge readouts. For variable-size representations supply a fixed `features` function and report the pooling choice.
