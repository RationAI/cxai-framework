# Live inference

From this checkout, run `scripts/live_demo.sh` and open [the local demo](http://127.0.0.1:8765/#demo/imagenet/lf_cbm/terms/0). Datasets marked **live** run on the local CPU. Opening `docs/index.html` directly checks for this server at port 8765. When available, it opens the full demo at the same example. Without the server it shows the bundled examples and can load individual recordings over the network. Checkpoints, photographs and optional local libraries stay under the ignored `build/` directory.

## Recorded gallery

[Try the gallery](https://raw.githack.com/RationAI/cxai-framework/refs/heads/demo/agent-explanations/docs/index.html#demo/imagenet/resnet50/ice/0) without installing any weights. Each of 37 dataset, model and method combinations has four selected inputs. The 148 runs include 96 image predictions with explanations and 52 text explanations across 13 GPT-2 layers. Several runs reuse the same input so you can switch models, layers or methods. Each recording includes both **Original** and **Extended**. The gallery fixes the target to the predicted class or token. Uploads, editing and choosing another class require live inference.

Under **Show evidence → Explanation steps**, open **How the concepts were named** to see a namer's prompt, reference examples and reply. LF-CBM already supplies names. ImageNet dictionaries and CRP use class-specific references. For the other linear classifiers, the namer sees three patches from different high-response photos out of 200 ImageNetV2 references passed through the same backbone. GPT-2 names refer to one SAE layer and feature ID. The namer sees short contexts ending at peak responses on up to four of 512 other LAMBADA passages, with the token in double brackets. Where a majority of marked tokens match after case folding and trimming spaces, the displayed name uses that token. Other GPT-2 label suggestions stay in the evidence panel. The observer sees the marked span with up to six tokens on either side and must copy a contiguous excerpt containing all marked tokens. If that fails, the reader uses their measured positions and the panel shows why. Features without a usable name retain their IDs. These labels are hypotheses. Inspect the observer's separate account of the current input before interpreting them.

The recordings prioritize the three highest positive relevances and ties for observation and feature naming. Lowering the threshold reveals additional measured peaks and terms without making new calls. The comparison notes describe these specific inputs, which were chosen to illustrate agreement, disagreement and score recovery.

## Try these comparisons

- [ImageNet](http://127.0.0.1:8765/#demo/imagenet/lf_cbm/terms/0) and [Places365](http://127.0.0.1:8765/#demo/places365/lf_cbm/terms/0) score the same eight [photographs](https://github.com/EliSchwartz/imagenet-sample-images). One predicts an object class, the other a scene. Only ImageNet has reference labels for these photos. **Try your own image** accepts local PNG, JPEG or WebP files. The displayed crop is what the classifier sees.
- [CIFAR-10](http://127.0.0.1:8765/#demo/cifar10/lf_cbm/terms/0), [CIFAR-100](http://127.0.0.1:8765/#demo/cifar100/lf_cbm/terms/0) and [CUB](http://127.0.0.1:8765/#demo/cub/lf_cbm/terms/0) offer the same comparison. Switch between a [Label-free CBM](https://github.com/Trustworthy-ML-Lab/Label-free-CBM) and a separately fitted classifier on the same backbone. The first uses published concept names. The baselines use feature indices. Changing the classifier can change the answer.
- [LAMBADA](http://127.0.0.1:8765/#demo/language/gpt2/12/0) uses [GPT-2 Small](https://huggingface.co/openai-community/gpt2) with one of [13 trained residual SAEs](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted). Edit a passage and compare the output SAE with a pre-block SAE. The original prediction stays fixed. The reconstruction can change its logit. Feature IDs belong to one dictionary only. The reference is a word, which can span several tokens.

The samples come from the test splits of [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10), [CIFAR-100](https://huggingface.co/datasets/uoft-cs/cifar100), [CUB](https://data.caltech.edu/records/65de6-vp158) and [LAMBADA](https://huggingface.co/datasets/EleutherAI/lambada_openai). They illustrate individual predictions and do not estimate accuracy.

## What the extension adds

**Original** shows model responses and any existing score decomposition. **Extended** adds maps. The slider selects each concept whose relevance strictly exceeds the threshold (default 0.10). At 0 it selects all positive relevances. At 1 it selects none. Tied concepts enter or leave together. For additive scores the percentage alongside the count reports the selected share of absolute attribution for each target, excluding the baseline. The score check always includes all signed terms.

Moving the slider reuses the computed evidence. The three most relevant concepts and ties can use observer calls. Additional descriptions use measured peaks. For CRP, those peaks come from channel effects on the feature grid when input propagation is unavailable. For GPT-2, relevance derives from effects measured along the removal path. **Show evidence** includes scores, localized signals, downloadable numerical data and the prompts and replies for observer calls.

For the linear baselines and LF-CBM, standardized responses times class weights sum to the selected logit after adding the intercept. The extension distributes each term over a 7 × 7 grid. For CLIP RN50, the global attention token and output bias are distributed uniformly. This is a decomposition of the pooled output, not an intervention on pixels. Sigmoid maps standardized responses to bounded presences.

For text, each prefix includes a start token and at most 127 other GPT-2 tokens. The selected SAE reads the centered residual stream. The original winning token is scored again after decoding and running the remaining transformer. The extension ranks active token–feature pairs by absolute activation times gradient at this reconstruction. It removes up to 12 in that fixed order, measuring the logit before each removal minus the logit afterwards. These order-dependent changes plus the final remaining score recover the **reconstructed** logit by telescoping. Untested activations remain in that score. Zeroes outside the selected path denote no allocated effect. The path identifies which pairs were tested. The peak bounded response over tokens gives presence.

In both domains relevance is one minus the exponential of the negative absolute term, distributed over locations in proportion to absolute local effects. The writer has no access to the original score. Live runs use supplied labels or component IDs when no naming references are installed. For photographs the summary combines the measured peak position with the observer’s tentative identification of the highlighted content. The identification can be wrong even when the score is recovered exactly. Inspect the marked photo and the raw reply under **Explanation steps**.

## Explain an ImageNet logit

[Select a photo and target](http://127.0.0.1:8765/#demo/imagenet/resnet50/ice/0). **Predicted class** follows the winner. Choosing another logit leaves the prediction intact. Switching the explanation method keeps the chosen target. All three classifiers share the same frozen ResNet-50 feature grid. The selected row of each classifier is folded through its own projection, scaling and intercept. A reconstruction always uses that same output row.

The local fits use ten [ImageNetV2 Matched Frequency](https://huggingface.co/datasets/vaishaal/ImageNetV2) reference photos per class. These small fits illustrate the methods and are not the authors’ checkpoints. Each bank is keyed by the backbone, feature layer, fitting recipe version and class ID. The class defines the reference set. The classifier weights enter when scoring its concepts. Concept IDs across different banks need not correspond. **Show evidence → CXAI output** shows high-response patches from three distinct reference photos per concept, when available. The raw CXAI output keeps its component IDs.

### Where ImageNet names come from

**Show evidence → Explanation steps → How the concepts were named** shows the actual naming input, prompt, raw answer and displayed name. A local vision model gets a single strip of three high-response patches from different reference photos for the selected class. Each patch is centered as closely as possible on a peak response, or is a CRAFT training crop. The namer receives neither the class name nor the queried image. The observer separately sees the current relevance overlay.

The eight demonstration classes have a small [reference catalogue](../scripts/pretrained/reference_labels.json). Qwen3-VL 2B proposed descriptions. A second AI compared each proposal with the three reference patches, refined the wording or left the ID when the evidence was unclear. MCD’s residual keeps its ID. These are hypotheses about visual similarities. Several concepts can show the same pattern, and a label alone cannot establish what a component detects.

With the local vision model enabled, CRP names the three strongest nonzero channels by absolute contribution, including ties. Other targets can also generate names on first use. These live labels have no second review. Each call needs three positive reference responses. The cache separates class, method, component and shared backbone version and checks the prompt, vision model filenames and input strip. The three classifiers share the same reference activations for a given class. Their weights determine the contributions separately.

- **ICE** fits six nonnegative directions to 490 grid cells. A mean coefficient times a class weight contributes to the reconstructed logit.
- **MCD** uses sparse subspace clustering and six rank-four bases. The residual is a seventh block. Including it recovers the original logit.
- **CRAFT** fits six nonnegative directions on 90 overlapping 112-pixel crops. Original shows Sobol sensitivity and detector Grad-CAM. Extended adds the affine attribution of each pooled coefficient and distributes it over its Grad-CAM response.
- **CRP** uses the frozen channels directly. The affine layer terms and bias recover the selected logit. For the three strongest channels by absolute contribution, including ties, Zennit propagates each channel separately with the epsilon-plus rule, excluding biases. The input map sums the propagated values in 32-pixel tiles. Stabilization can change their sum. Remaining channels show layer effects only.

The extension maps nonnegative responses to presence by one minus the exponential of the negative response. These display values are not calibrated probabilities. For MCD the response is the mean component norm. CRP uses the sum of channel activations. Reference patches and the current input play different roles. The observer sees the current photo beside a copy with all peak cells outlined in pink.

## Set up another checkout

The following targets Linux CPU with the repository's Python 3.11 environment. Install torchvision from the CPU index matching the installed PyTorch version. The CUB backbone uses only the PyTorch part of pytorchcv.

```bash
uv sync
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torchvision==0.29.2
uv pip install 'transformers==4.57.3' 'openai-clip==1.0.1' 'setuptools==80.9.0'
uv pip install --no-deps pytorchcv==0.0.74
.venv/bin/python scripts/pretrained_assets.py build/pretrained
# Optional ImageNet methods. Download about 1.2 GB and fit the demo classes once.
uv pip install --no-deps zennit==0.5.1
PYTHONPATH=scripts:src:examples OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m pretrained.discovery build/pretrained --download
scripts/live_demo.sh
```

With the default local vision weights installed, run the following to prepare any fitted classes ahead of time. The command reuses matching labels.

```bash
PYTHONPATH=build/live-deps:scripts:src:examples OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m pretrained.naming build/pretrained
```

Add `--classes 340 281` to either command to select zero-based class IDs. A new target can also be fitted on its first use. Later requests reuse the local bank. CRP works without fitting, with reference patches available when the archive is present.

The downloader accepts `--groups language --layers 12 6` for a smaller first run. If Google Drive requires manual download, pass `--archive /path/to/saved_models.zip` with the authors' [released archive](https://drive.google.com/file/d/1fOUVzBpEt75s5IzY1HqcXiu6x9a830u7/view). To add CUB, put the extracted dataset and ResNet-18 checkpoint described in [Bird photographs](verbalization.md#bird-photographs) under `build/pretrained/cub/`. The demo selects one held-out image per species. To enable the [optional local observer](verbalization.md), install llama-cpp-python with multimodal support and pass `--vision MODEL.gguf PROJECTOR.gguf` to the launcher. Keep the server on loopback.

Run the optional smoke test with `CXAI_PRETRAINED=build/pretrained .venv/bin/python -m pytest -q tests/test_pretrained.py`. It checks both versions on one input for each installed combination.

## Reproduce the recordings

With the checkpoints and dependencies above installed, run from the project root. The first step also needs the ImageNetV2 reference archive and the local vision model. The JSONL file provides separate text references. The gallery excludes the first 20 passages and checks for overlap with the selected prefixes.

```sh
export PYTHONPATH="$PWD/build/live-deps:$PWD/scripts:$PWD/src:$PWD/examples"
curl -fL https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl -o build/pretrained/lambada-ref.jsonl
.venv/bin/python scripts/record_gallery.py --collect --references --export build/gallery-export
node tests/gallery.cjs
```

Collection resumes from `build/gallery`. Use a fresh staging directory when changing checkpoints or inputs. The export directory contains one gzip JSON per run. Serve these files with cross-origin reads allowed, then run `scripts/record_gallery.py --base URL` with the same interpreter and rebuild `docs/index.html` with `scripts/meeting.py`. The published gallery pins the data to a commit on the [recordings branch](https://github.com/RationAI/cxai-framework/tree/demo/recordings). With Chrome and Playwright installed, run `node tests/gallery_browser.cjs` to test replay on desktop and phone layouts.
