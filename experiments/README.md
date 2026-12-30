# Reproducible experiments

For a new study, start with the [fixed-output experiment runner](study.md). It saves reusable fitted parameters, split IDs and per-example errors. The [paper build](../paper/README.md) reproduces the separate evaluation of published methods.

The examples below run from the repository root after `uv sync`. The default runs are small checks of the explanation pipeline. They do not measure semantic interpretability or establish a ranking of methods. The seed fixes the data split. Training results may vary slightly across CPU backends and thread counts.

## Handwritten digits

```sh
uv run python experiments/images.py --seed 13 --k 3
```

Train a CNN on a stratified 80% split of scikit-learn digits. Explain logit 3. ICE, MCD, PCA and the sparse autoencoder fit on training threes, with evaluation across **all** held-out classes. MCD includes an additional residual block. TCAV uses two observable annotations on all training digits and reports the sign fraction on test threes. The affine prediction head makes each directional derivative constant. The mask readouts refer to the first held-out example.

## Natural photographs

Use an environment containing a compatible PyTorch and torchvision pair. The first run may download the ResNet-50 ImageNet V1 weights. With no directory, fit on the first scikit-learn sample photograph and test on the second. This only checks interoperability.

```sh
uv run --with torchvision python experiments/images.py --photos
uv run --with torchvision python experiments/images.py --directory /path/to/photos --target 42 --k 5
```

Supply separate `fit/` and `test/` directories of JPEG or PNG images. Select fitting images belonging to the target class. If omitted, the target is the highest-scoring class of the first fitting image. The script checks the decomposed logit against the full network before comparing the methods.

## Next-word prediction

```sh
uv run python experiments/language.py --seed 13 --k 8
uv run python experiments/language.py --corpus /path/to/plain-text.txt
```

The offline example reads scikit-learn dataset descriptions. A small GRU learns next-word prediction on the first 80% of tokens. Fit a sparse dictionary on training states and use the same affine attribution and localization readout as for images. The target is the most frequent alphabetic token in the training vocabulary. Evaluate prefixes of lengths 5, 9 and 12 on the remaining text. The experiment measures recovery of one logit, independently of next-word accuracy.

## Kandinsky-style concept naming

Run `uv run python scripts/kandinsky.py` to train the CNN, fit ICE and print the test measurements. The [scene generator](../examples/cxai_demos/kandinsky.py) uses the [Kandinsky figure convention](https://github.com/ml-research/kandinsky_generator) with two custom rules. Every scene has one red, one blue and one yellow object. The CNN predicts two binary labels independently, the presence of a red triangle and the presence of a blue square. A positive logit means yes. Each combination of answers occurs equally often.

The CNN trains on 768 images. ICE learns five blocks from the first 64 training images, shared across both logits. A separate set of 48 images supplies the naming panels. The explorer shows the first four of 128 test scenes. Each split uses the same scene distribution, so this tests new arrangements of familiar shapes.

| Target | CNN correct | ICE correct | RMSE between logits | Largest absolute error recovering the induced logit |
| --- | ---: | ---: | ---: | ---: |
| Red triangle | 128/128 | 128/128 | 0.048 | 0.0000015 or less |
| Blue square | 128/128 | 128/128 | 0.086 | 0.0000020 or less |

Run `uv run python scripts/kandinsky.py --method mcd` to fit MCD on the same model and images. The CNN is retrained from seed 17. To avoid a rank-zero cluster of identical background cells, we remove exact duplicate feature vectors before sampling. The fit uses sparse subspace clustering on 448 distinct nonzero cells, followed by two principal directions per cluster. The four subspaces and their orthogonal residual are shared by both logits. We chose the sample size by inspecting rank and conditioning on training features. The sparse solver can stop early for linearly dependent features.

| Target | CNN correct | MCD correct | RMSE between logits | Largest absolute error recovering the induced logit |
| --- | ---: | ---: | ---: | ---: |
| Red triangle | 128/128 | 128/128 | 0.0000088 | 0.0000024 or less |
| Blue square | 128/128 | 128/128 | 0.0000134 | 0.0000039 or less |

Retaining the residual makes reconstruction exact up to numerical precision. These measurements do not establish that the learned subspaces identify individual shapes. For example, on images containing a blue square, MCD blocks 3 and 4 contribute −9.92 and +10.76 on average to the blue square logit. Large opposing terms can cancel.

For ICE, inspect blocks 2 and 3. Block 2 contributes an average of +5.87 to the red triangle logit when the triangle is present and +0.09 otherwise. For block 3 and the blue square logit the averages are +3.83 and +0.05. These numerical differences do not establish that the generated names identify the shapes.

For ICE, the two targets select the same attribution panels in this run. For each block, ICE multiplies the same nonnegative coefficient field by a fixed class weight. For a nonzero weight, ranking inputs by absolute attribution cancels that factor. Normalizing the sign-aligned map for display also cancels it. The sign and magnitude still matter for explaining the score. Presence instead ranks by the area of a thresholded mask.

To regenerate [the recorded panels and scores](../examples/web/kandinsky.json), use the [local vision setup](../docs/verbalization.md) and run the following in that environment. The second command asks an open naming question on exactly the same images and leaves the recorded names unchanged.

```sh
python scripts/kandinsky.py --vision /tmp/cx-v2.gguf /tmp/cx-v2-proj.gguf
python scripts/kandinsky_prompt.py /tmp/cx-v2.gguf /tmp/cx-v2-proj.gguf
python scripts/build_explorer.py
```

### Naming results

Qwen3-VL 2B identified the red triangle in block 2 and the blue square in block 3 under both naming routes. The prompt asks for a color and shape without supplying either target. Some blocks contain mixed evidence. A single name cannot describe all their reference crops.

An earlier SmolVLM 500M trial on panels showing both original images and crops returned “CENTER” and “Shades” for the same two presence blocks. The model, panel layout and prompt all changed, so the comparison cannot isolate the effect of any one change. The held-out numbers above measure classification and recovery, not naming accuracy.

### Regional concepts on both Kandinsky tasks

Run `uv run python scripts/kandinsky.py --method ace` or `uv run python scripts/kandinsky.py --method craft`. The two [region variants](../examples/cxai_demos/shape_concepts.py) use the same 64 training inputs as ICE and MCD for each task. Fixed quadrants exploit the scene layout. Neither fitting procedure uses object masks or concept annotations.

- **ACE** isolates nonempty quadrants on a white canvas, clusters their pooled CNN features into four groups and fits one logistic separator per cluster. The extension fits a least-squares decoder from the four separator scores to pooled features on whole training images. Its maps use changes from inserting and removing quadrants.
- **CRAFT** learns four nonnegative directions from CNN features pooled independently on each crop. It fits coefficients on the whole image and reports Sobol sensitivity. The extension allocates signed terms over the detector maps.

Both extensions use integrated gradients (IG) from zero concept coordinates. Their reference is the induced score at zero, which can differ from the CNN bias for ACE. On the 128 shape scenes, each extended method got both labels right on every scene. The logit RMSEs for red triangle and blue square were 0.0192 and 0.00862 for ACE, and 0.109 and 0.132 for CRAFT. Add `--vision /tmp/cx-v2.gguf /tmp/cx-v2-proj.gguf` to regenerate the panels and saved names.

## Counting triangles with a color shortcut

Run `uv run python scripts/triangle_count.py` to train and evaluate locally. To regenerate the [explorer examples](../examples/web/triangles.json) with visual names, use the [local vision environment](../docs/verbalization.md#run-locally) and run `python scripts/triangle_count.py --vision /tmp/cx-v2.gguf /tmp/cx-v2-proj.gguf`, record the default example with `python scripts/record_agents.py /tmp/cx-v2.gguf --method triangles`, then rebuild with `uv run python scripts/build_explorer.py`. New recordings omit the editorial notes attached to the saved answers.

The label is yes if at least two of the red, blue and green objects are triangles. Training uses 640 balanced scenes, with an orange diamond for yes and purple for no except in 16 randomly selected scenes. A CNN learns the counting logit alongside three auxiliary logits for detecting a triangle of each color. Only the counting logit is explained. ICE fits three nonnegative directions and MCD fits three rank-two subspaces on the same 64 positive training images. MCD also retains the residual.

We used 80 paired development layouts to look for models and dictionary sizes showing all four outcomes. Naming uses 24 separate paired layouts. The test set contains 128 new layouts, each rendered twice with only the diamond color changed. The CNN got 232 of 256 answers right. Changing the diamond flipped its decision on 24 of 128 layouts.

| Recovery | CNN right, agrees | CNN right, flips | CNN wrong, agrees | CNN wrong, flips | Logit RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| ICE | 211 | 21 | 16 | 8 | 1.187 |
| MCD | 232 | 0 | 24 | 0 | 0.00000172 |
| CRP | 232 | 0 | 24 | 0 | 0.00000163 |
| ACE + IG | 228 | 4 | 20 | 4 | 0.189 |
| CRAFT + IG | 230 | 2 | 23 | 1 | 0.480 |

A logit above zero means yes. Agreement compares signs after recovering the logit from all signed terms and the reference. CRAFT agrees more often than ACE, yet ACE has the smaller root mean squared error. Neither measure assesses concept names.

For each agreement group the explorer shares the closest ICE match where possible, preferring scenes with both absolute logits above 0.25. For reversals it maximizes the smaller absolute logit separately for each method. Both diamond colors are available for each selected scene. The counts cover all test scenes.

**What does the residual do?** Keep the three learned MCD projections and classifier bias fixed, then omit the residual contribution. Agreement drops to 239/256 and the logit RMSE rises to 0.612. Of the 17 changed decisions, 16 were correct CNN decisions. The residual contains whatever the learned subspaces miss. It need not describe a single visual concept.

**Channel comparison.** [Counting CRP](../examples/cxai_demos/count_crp.py) requires no concept fitting. Each of the 24 channels contributes its spatial mean times its classifier weight. The bias stays separate. Each channel seeds propagation through max-pool winners, with batch normalization folded into the convolution weights. We use positive products on hidden activations and the bounded RGB rule at the input. If the denominator vanishes, split the seed equally among valid inputs. The extension bounds mean activation with 1 − exp(−mean) and distributes that value over the propagated channel map. Pixel sums recover the corresponding signed terms or bounded presences. Exact recovery alone does not establish that the generated names are accurate.
