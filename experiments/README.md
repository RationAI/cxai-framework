# Reproducible experiments

Run from the repository root after `uv sync`. Each command prints JSON. The default runs are small checks of the explanation pipeline. They do not measure semantic interpretability or establish a ranking of methods. The seed fixes the data split. Training results may vary slightly across CPU backends and thread counts.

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
