# Verbalizing a realization

The [agent package](../src/cxai/agents) operates on evidence from a realization. Use `cxai.explain` for the method’s numerical output and `cxai.agents.explain` to select concepts, read evidence and write a description. Pass the original score to `cxai.agents.report` separately. The [meeting demo](#one-protocol-for-the-meeting-demo) uses these stages. The explorer uses `cxai.agents.verbalize` with its own coverage policy.

Open [the framework guide and demo](index.html). Change the diamond color, then select **Open extended explanation**. In **Show evidence → Explanation steps**, select a concept to inspect the observer’s input, exact prompt and raw reply.

### One protocol for the meeting demo

Choose **Original** to inspect the method’s numerical output before extension, even if the agent cannot run. Missing components are listed for the agent. A native activation or a signed contribution alone cannot fill a bounded presence or relevance slot. Choose **Extended** to return to the demo constructions. If a required input is still unavailable, the agent stays unavailable. An empty selection or an all-zero localization is distinct from a missing input.

**What and where** uses [one algorithm](../src/cxai/agents/located.py) for saved and live inputs. The demo selects concepts by [relevance threshold](live-inference.md#what-the-extension-adds), keeping exactly those with $r_i(x)>\varepsilon$ (default $\varepsilon=0.10$). For additive scores it reports the fraction of absolute attribution selected for each target. Observer calls cover the three strongest positive relevances and ties. Additional descriptions use measured peaks. The observer alone sees the localized signal. An image observer measures the peak positions from the map, then asks a vision model what appears there. For drawings it includes the measured position in the question. The call receives no concept name, target or original score. **Show evidence** opens the steps in order. Each visual call shows the exact image sent to the model, its prompt and the raw reply. The measured position appears separately. For text, the prompt includes the marked passage. **CXAI output** keeps the method’s numerical evidence separate.

The input encoding determines the visual input and instruction.

- **Kandinsky patterns** retain all maximally relevant tiles in full color against a blank background. The observer asks for a short clause beginning with “where”. Counts come from the visual call.
- **Handwritten pairs** use the same overlay. When a single digit slot is selected, the observer asks for a digit. The reply can disagree with the catalogue name.
- **Photographs** show the original beside a copy with the highest-relevance grid cells outlined in pink. All ties are included, even on dense maps. The observer describes the outlined content without the concept name. The reader combines the measured position with this tentative description. If the reply is empty, expresses uncertainty or only names a panel, the reader keeps the position. The raw reply remains visible. In [CUB 4077](http://127.0.0.1:8765/#demo/birds/resnet18/lf-cbm/4077), the peak for “a swift, acrobatic flight” is on a rock. The concept name alone would give a misleading impression.
- **Drawings** carry a mass per cell. For an equal-area grid with N cells, opacity is `1 − exp(−N v)` over a faint grayscale copy. Splitting each cell into four and dividing its mass equally preserves opacity. No map is divided by its maximum.
- **Pointwise intensities** use square-root opacity on the collection’s background, white by default. Overlays use the full frame. Nearest-neighbor enlargement sets a minimum long side of 160 pixels for tiles, 256 for masses and 192 for intensities.
- **Text** uses a contiguous excerpt containing all marked tokens. The observer accepts only an exact quote. For subwords, the prompt shows the marked span and up to six tokens on each side, retaining the original spacing. If the reply misses any mark, the reader reports the positions measured from the map.

The deterministic reader adds the name and flags zero reported presence. The writer attaches the numerical effect. A missing recording leaves a labeled preview with the effect alone. Raw replies, including errors and rejected phrasings, remain inspectable. The local server can run the exact calls.

### Reading the evidence

The [location function](../src/cxai/agents/location.py) takes only a nonnegative field and, for text, the corresponding tokens. It uses every position attaining the maximum. For images it first undoes any exact uniform repetition of rows or columns, so enlarging the map by repeating cells does not change the wording. It expresses cell centers in relative coordinates, using thirds of each axis for the words top, middle, bottom, left, center and right. Ties along an edge can share one direction. For text it quotes the tokens with their positions. A constant field has no distinct peak. These descriptions say nothing about how many objects are present. Any count in an observation comes from the observer.

The [adapters](../scripts/meeting_agent.py) select the target upstream. The model identifier, method identifier, input ID, answer key and scores stay out of the observer prompt.

Use **Show evidence → Explanation steps** to inspect the actual rendered inputs, prompts, replies and deterministic output. Recordings are matched by the full prompt and evidence. A missing recording never triggers a different agent. The local server can run a missing reading with a vision model. The same Qwen3-VL weights serve independent vision and text calls.

The meeting’s [Kandinsky comparison](index.html#demo/pairs/biased/ice3/red-purple) holds the classifier and the reference images fixed when varying the ICE dictionary size. We deliberately select 256 matching and 64 mixed training scenes, with 75% orange diamonds in each group. Each scene supplies two one-hot rows, one for its triangle pair and one for its diamond. The five column counts are 128 red pairs, 128 blue pairs, 64 mixed pairs, 240 orange diamonds and 80 purple diamonds. The feature Gram matrix is diagonal with those counts. The k most frequent axes therefore attain the best rank-k squared reconstruction error with nonnegative factors. At k = 5 all features survive. At k = 3 the mixed pair and purple diamond disappear. This frequency rule is specific to the one-hot setup. In the grouped view, we sum the two matching-pair attributions and combine their masks after fitting k = 5 to test concept naming. Only the selected view reaches the readers.

The [catalogue](../examples/web/meeting/agents.json) records six Qwen3-VL 2B naming calls with greedy decoding. Each call contrasts the first three highest-presence training examples with the last three lowest-presence examples. The positive panel shows localized crops, the negative panel full scenes. The formatter sorts and deduplicates comma-separated names. It never uses the size or shape of the mask to infer a count. The catalogue is fixed across inputs. Both classifier heads share these names because they use the same detectors. For relevance-based naming, build a catalogue separately for each target whose relevance evidence differs.

The selector returns a set of concept IDs. The deterministic writer receives the corresponding descriptions and attributions indexed by ID. It chooses the order of the explanation. It groups scalar effects by sign, strongest first, and describes opposing effects and cancellations. For minimum recovery, all tied minima have relevance 1 and all other concepts have relevance 0. Every threshold below 1 selects exactly the minima. The reporter uses the original score, all attributions and the selection. It states the baseline and any omitted effects separately, then checks the recovered score at the displayed precision. The induced prediction is available under **Show evidence → Explanation steps** for comparison.

The grouped Kandinsky example illustrates a naming error. A red pair or a blue pair gets the same name as a pair containing one of each color. Recovery is unaffected. These examples were used during prompt development.

### Checking changes to the demo

Run `scripts/check_demo.sh` with the project test dependencies, Node, Playwright and Chromium installed. Set `CHROME_BIN` to an installed Chrome executable if needed. The suite checks image registration, full-frame masking, color and object descriptions on the pattern drawings, score recovery and the displayed prompts. Inspect the desktop and phone screenshots in `build/observer-check/`. To compare new local model replies with the checked recordings, add `--live` and install the observer weights and Python dependencies described in [Live inference](live-inference.md). Set `CXAI_PRETRAINED` to the weights directory if it differs from `build/pretrained`.

These checks catch regressions on known inputs. They do not measure performance on new photographs. The raw observer can still misidentify an object. In particular, a correct numerical explanation does not validate the observer’s description.

### Rebuilding recordings

Rebuild the demo with saved replies, or regenerate the six naming calls with the same model and projector.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python scripts/meeting.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --with llama-cpp-python==0.3.38 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu scripts/meeting.py --record /tmp/cx-v2.gguf /tmp/cx-v2-proj.gguf
```

To regenerate observer and reader recordings, run the following with the same model and projector, then rebuild the demo with `scripts/meeting.py`. Add `--birds` after the two paths to record only local bird examples after installing them. That command updates the local data file directly. The recorded examples used Qwen3-VL-2B-Instruct Q4_K_M with the Q8_0 projector. For on-demand calls use the second command and open [the local demo](http://127.0.0.1:8765/).

```bash
uv run --with llama-cpp-python==0.3.38 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu scripts/meeting_recordings.py MODEL.gguf PROJECTOR.gguf
uv run --with llama-cpp-python==0.3.38 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu scripts/serve_explorer.py --vision MODEL.gguf PROJECTOR.gguf
```

### Bird photographs

The optional [bird builder](../scripts/meeting_birds.py) adds seven selected test photographs to a local copy of the demo. Download the following assets into one directory.

- Extract [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) to `CUB_200_2011/`, including the images, split and class metadata.
- Extract the [published Label-free CBM weights](https://github.com/Trustworthy-ML-Lab/Label-free-CBM) to `saved_models/cub_lf_cbm/`. Keep the concept list, projection, normalization statistics, class weights and biases together.
- Extract [ResNet-18 for CUB](https://github.com/osmr/imgclsmob/releases/download/v0.0.344/resnet18_cub-2333-200d8b9c.pth.zip) to `resnet18_cub-2333-200d8b9c.pth`.

From the repository root, use the existing environment with the optional backbone package. The model uses only the PyTorch implementation of ResNet. The script implements the PIL resize, center crop and normalization directly.

```bash
uv sync
uv pip install --no-deps pytorchcv==0.0.74
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python scripts/meeting_birds.py /path/to/assets --check-species
```

Open `docs/index.html` and choose **Bird photographs**. The optional `docs/local/birds.js` contains the 224 × 224 crops and stays outside version control. To select other test images pass `--ids 721 896`. The optional check runs the first test image of each species in metadata order. It measures classification accuracy on that subset and the maximum absolute difference between the winning logit and the bias plus all terms.

The model supplies 208 names and standardized responses. For each image the demo explains the winning species’ logit. The original summary lists the three strongest absolute contributions. The extended summary uses the relevance threshold. For example, on image 721 a below-average response and a negative weight together support Indigo Bunting. On 896 the recovered score agrees with a wrong prediction. On 179 the learned label “a large, black spider” merits scrutiny even though the prediction is correct.

The demo adds sigmoid presence, bounded relevance and spatial explanations. Applying the same standardized projection to each cell before global averaging gives local responses whose mean equals the original response. The concept map applies the sigmoid to each local response. Each cell contributes its response times the class weight divided by 49. The signed grid sums to the attribution. Relevance is 1 − exp(−|attribution|), allocated in proportion to absolute cell contributions. Zero mass gives a zero map. The overlay marks a peak of this allocation and does not establish that the named object occurs there.

## Archived experiments

The following notes cover earlier experiments with different interfaces and prompts. To reproduce their pages locally in `build/legacy/`, run both commands from the repository root. They leave the current demo unchanged.

```bash
uv run python scripts/build_explorer.py
uv run python scripts/presentation.py
```

Open [the explorer](../build/legacy/index.html) locally, choose **Vehicle drawings → Four-part classifier → ICE → Extended**, and select a target. The image summary appears below the prediction. Expand **Explanation evidence** to see how concepts were selected, inspect reference crops and read the original agent calls. **Full CXAI output** compares predictions, values and maps across all concepts, including those omitted from the summary. Choose the basket bicycle first. Switch to **MCD** without changing the model or input. With provided names and 95% coverage, ICE selects wheels (+3). MCD selects wheels (+3) and basket (+2). Change the target to Motorcycle to see wheels (+1) and helmet (+3) instead. Choose **Sample photographs** to see ResNet-50 on the palace or the flower. Expand any stage to inspect the inputs and raw response.

The offline page includes a rule baseline for all methods and recorded language model calls for selected extended examples. The baseline uses only available measurements. A partial method can leave very little to say. The local server can run fresh calls on the packaged examples.

### Present one example at a time

Open the [standalone presentation](../build/legacy/presentation.html) or visit the [local presentation](http://127.0.0.1:8765/legacy/presentation.html) after starting the server. **Show evidence** reveals the terms that went into each explanation. On the local server, **Run the agent again** repeats the language calls using the saved concept evidence. Results from a new run appear separately so that the tour keeps its original examples.

### Which detections are enough for a Yes?

Open [the NSFR examples](../build/legacy/presentation.html#slide=9). Click a group to keep only its members, then click a shape to remove or restore it. The result below the picture changes immediately. The prediction, agent response and **Show evidence** describe the full scene. The thumbnails offer ten selected scenes across three tasks.

We ran [Shindo, Dhami and Kersting’s Neuro-Symbolic Forward Reasoner](https://arxiv.org/abs/2110.09383) on every test PNG in the [released demos](https://github.com/ml-research/nsfr/tree/e96faeba2d5ff15b9203992cbc9e977d0ff81e5b). The three configurations use a shared pretrained YOLOv5 detector, task-specific logic and, for the two distance tasks, a trained proximity predicate. No training was needed. These are our single-image runs on the small bundled splits.

| Task | Correct | Try |
|---|---:|---|
| Red Triangle | 39/40 | [Two separate pairs each suffice](../build/legacy/presentation.html#slide=10). [Another pair](../build/legacy/presentation.html#slide=12) gives Yes on a No image. |
| Two Pairs | 20/20 | [Remove any object](../build/legacy/presentation.html#slide=13) from the matching circles and different-colored squares. |
| Close By | 40/40 | [Compare three overlapping pairs](../build/legacy/presentation.html#slide=14) with the agent’s wording. |

The release provides the images, labels, weights, clauses and reasoner. Our [CPU adapter](../scripts/nsfr_detector.py) loads the pinned detector, uses 128 × 128 RGB input and applies class-aware suppression. We use four reasoning steps, a strict score threshold of 0.33 and one slot per object constant in the task’s logic (six for Red Triangle, four otherwise). We evaluate each image and subset separately because the release’s smooth OR can normalize across a batch. Scores are reasoning outputs, not calibrated probabilities.

Our [CXAI realization](../examples/cxai_demos/object_evidence.py) treats each detection as an 11-component concept representation with its box, color, shape and confidence. The encoder and decoder preserve these vectors. We enumerate every subset by zeroing excluded vectors **after detection**. The browser replays those scores. Removing pixels and running the detector again could give different results.

- **Sufficient groups** lists every subset that gives Yes while all its proper subsets give No. These groups can overlap.
- **Object Shapley** averages the score change from adding each object over all possible orders. The empty scene score plus the contributions recovers the full score before rounding. On [the same Red Triangle scene](../build/legacy/presentation.html#slide=11), no single removal changes Yes to No, yet four objects receive substantial credit.
- The language readers get one group each, or a description of a scene where no subset worked. In Shapley mode they get one leading contribution each, keeping the top two magnitudes and any ties within 0.001. The writer sees only reader responses. The group evidence already implies the decision. Agent calls test whether the verbalization preserves this evidence. We refined prompts on these examples and retained the raw outputs.

To reproduce the [saved inputs and outputs](../examples/web/nsfr.json), run the following from the project root after downloading the language model below. The detector and proximity weights stay in the upstream checkout. See the [NSFR license](NSFR-LICENSE.txt).

```sh
rev=e96faeba2d5ff15b9203992cbc9e977d0ff81e5b
curl -fL "https://codeload.github.com/ml-research/nsfr/zip/$rev" -o /tmp/nsfr.zip
unzip -q /tmp/nsfr.zip -d /tmp
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 uv run --with opencv-python-headless==4.12.0.88 --with lark==1.3.1 --with tqdm \
  --with llama-cpp-python==0.3.38 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
  scripts/record_nsfr.py "/tmp/nsfr-$rev" /tmp/cx-v2.gguf
uv run python scripts/presentation.py
```

### Do the triangles match in color?

The [Kandinsky color pairs](../build/legacy/presentation.html#slide=1) experiment holds three things apart. Compare the model decision to the visible rule, the sum of concept contributions to the model score, and the agent’s words to the evidence it received. The [counting example](../build/legacy/presentation.html#slide=5) also lets you name a concept before revealing the visual agent’s guess. These are selected demonstrations. They measure neither general agent accuracy nor human understanding.

Both models share a CNN trained to classify the contents of individual tiles. The decoder uses the known scene structure of two triangles, one diamond and one circle to assign the tiles. A fixed rule groups the inferred triangle colors into red/red, blue/blue or mixed. A learned linear head adds one pair weight and one diamond weight. The biased head saw orange for every match and purple for every mismatch. The balanced head saw each color equally often within both labels. The latter learned the same contribution for both diamonds, so switching colors leaves its score unchanged.

Each head trained on 512 layouts. The test set contains 256 new layouts, each rendered twice with only the diamond color changed. The biased head got 256 of 512 answers right and flipped on every swap. The balanced head got 512 right and never flipped. This is a controlled task with explicit supervision for the visual categories and a known layout.

The full bottleneck retains both terms. ICE fits a three-direction nonnegative dictionary on the biased training split’s positive examples. Its two positions represent the pair and the diamond. The three observed categories are both matching pairs and orange. The dictionary therefore misses purple and mixed pairs. Keeping this dictionary fixed makes it possible to vary the classifier independently. A reader receives a single named signed contribution and its direction. The writer sees only reader responses, ordered by absolute contribution. Prompts were refined on these examples. The page shows the recorded outputs without correcting errors.

To reproduce the matching experiment, run `uv run --with llama-cpp-python==0.3.38 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu scripts/record_pairs.py /tmp/cx-v2.gguf` with the local model below. Then run `uv run python scripts/presentation.py`.

### Talk with spatial evidence

The [talk](../build/legacy/talk.html#slide=1) revisits two of the scenes above with a different prompt protocol. The older sign-only condition remains in the standalone tour and on slide 16. The same trained detector and decision heads produce the scores in both versions.

1. For each concept axis, the detector selects the tiles that supply that feature. The maximum of its binary mask is the presence. We rank training images by presence and break ties in dataset order, skipping duplicate crops. The visual call sees the three positive examples as cropped rows. It names the repeated color and shape. The number of occupied tiles determines whether to describe a pair.
2. We divide each absolute attribution by the sum of absolute attributions. We then share that relevance equally among the concept’s tiles. Each reader gets a name, the nonzero positions and relevance values, and one signed attribution for the entire concept. These masks use the detector’s assignments as a spatial extension to both methods.
3. The writer combines the reader replies using the additive recovery rule, the starting score and the total for the selected concepts. Code computes this total before rounding and labels it a subtotal for partial selections. The interface separately shows the fraction of absolute attribution passed to the readers. The original classifier score and the correct label stay outside the prompts. The interface displays them separately.

The prompts were refined on these scenes. [Recorded calls](../examples/web/talk/agents.json) include full and largest-only selections. To reproduce the main condition with the same local dependencies, run the following from the repository root.

```bash
PYTHONPATH=examples uv run --with llama-cpp-python==0.3.38 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu scripts/record_talk.py /tmp/cx-v2.gguf /tmp/cx-v2-proj.gguf
uv run python scripts/presentation.py
```

### Handwritten addition

The digit classifiers train on 1,437 handwritten images from scikit-learn and predict a digit for each side. A fixed rule adds those predictions. The CNN got 62,130 and the linear classifier 60,383 of 64,620 sums correct. These are all unordered pairs of different images from a single 360-image test split. Pairs reuse images. The five illustrated pairs were selected to show particular successes and failures.

The full bottleneck retains both predictions. ICE fits a six-direction nonnegative dictionary to the same one-hot digit predictions on the training set. In this example the six most frequent coordinates solve the rank-six reconstruction problem. Each reader sees one nonzero term with a position and digit. The writer sees only reader responses. The recordings include incorrect statements.

Rebuild the page with `uv run python scripts/presentation.py`. To retrain both classifiers and replace the saved digit recordings first, run `uv run --with llama-cpp-python==0.3.38 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu scripts/record_sums.py /tmp/cx-v2.gguf` with the model below.

## More examples in the full explorer

- [Six crops agree](../build/legacy/index.html#dataset=triangles&method=craft&input=t123&route=presence&coverage=100). Open **Inspect the crops**. CRAFT finds a clear red-triangle pattern, but one of its other concepts mixes shapes. Compare [MCD on a different scene](../build/legacy/index.html#dataset=triangles&method=mcd&input=t70&route=presence&coverage=100). It recovers the CNN score even though its concepts are hard to name.
- On **Vehicle drawings → Four-part classifier**, choose the bicycle with a basket. Switch from **ICE** to **MCD**. Both assign 3 points to the wheels. MCD also retains the basket in its residual block and recovers the full bicycle score of 5.
- [Explore all eight combinations of model, method and agent](../build/legacy/index.html#view=states). Switch between tea, mail and files to see a correct explanation of a wrong answer or a writer inventing a preference.
- [Why “cup” rather than “pot”?](../build/legacy/index.html#dataset=text&method=axbench&target=compare) Replace “into” with “from”. The predictor changes its choice, yet the two concept readers give exactly the same explanation. Select **Add Direction** and try again. Inspect the writer's earlier mistake under **When the writer invents a preference** on the initial two-concept example.
- On **Kandinsky · Count triangles**, [start with the purple diamond](../build/legacy/index.html#dataset=triangles&method=ice). ICE gets the label right while the CNN gets it wrong. [MCD reproduces the mistake](../build/legacy/index.html#dataset=triangles&method=mcd&coverage=100), yet the agent misreads the numbers. Compare the arithmetic and the replay, then switch the diamond to orange. Try the [ACE](../build/legacy/index.html#dataset=triangles&method=ace) and [CRAFT](../build/legacy/index.html#dataset=triangles&method=craft) reversals or click any recovered score to compare methods on the current scene.
- [Compare ICE, MCD and CRP on one triangle](../build/legacy/index.html#dataset=triangles&method=crp&input=t70&coverage=50). ICE reverses the correct CNN decision. MCD needs the residual to recover it. In CRP, move coverage from 50% to 100% to see why the strongest channels alone point the wrong way.
- On **Kandinsky patterns**, compare **ICE**, **MCD**, **ACE** and **CRAFT** on the same trained **Shape CNN**. Switch between Red triangle and Blue square. Adjust **Relevance coverage** to see how many concepts the summary uses and how much omitting the others changes the recovered score. [Recorded examples and live local setup](verbalization.md).

## Run locally

After `uv sync`, download the Qwen3-VL 2B model and matching vision projector. Both stages run locally.

```sh
base=https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main
curl -fL "$base/Qwen3VL-2B-Instruct-Q4_K_M.gguf" -o /tmp/cx-v2.gguf
curl -fL "$base/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf" -o /tmp/cx-v2-proj.gguf
uv run --with llama-cpp-python==0.3.38 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu scripts/serve_explorer.py /tmp/cx-v2.gguf --vision /tmp/cx-v2.gguf /tmp/cx-v2-proj.gguf
```

Open [the fourth shape scene](http://127.0.0.1:8765/legacy/index.html#dataset=kandinsky&model=shape-cnn&method=ice&input=k4&version=Extended&route=presence). **Local model · live** uses saved names and runs fresh text calls. **Vision + text · live** reruns naming too. Choose either live engine and click **Verbalize** to replace the preview. The server takes only example identifiers and looks up precomputed CXAI evidence. Live names appear with the response so you can compare them with the saved names.

## Explaining a word choice

[Start with the paired next-token example](../build/legacy/index.html#dataset=text&method=axbench&input=into&target=compare). This is a fixed toy predictor with no ground-truth continuation. It remembers the pouring action, the beverage and the direction. Each concept reader receives just the concept name, the first token with the largest absolute detector response and the signed terms for two anonymous options. The writer sees only reader responses. The interface displays the candidate names and the original logits separately.

| Prefix | Predictor · cup / pot | Pouring + Beverage | Add Direction |
| --- | ---: | ---: | ---: |
| She poured tea into the … | 4 / 2 | 3 / 3 | 4 / 2 |
| She poured tea from the … | 2 / 4 | 3 / 3 | 2 / 4 |

Pouring adds 1 and Beverage adds 2 to both candidates. The two-concept AxBench extension cannot explain their ranking. The generative CB-LLM extension also produces a tie because it fixes the auxiliary coordinate at zero. **Add Direction** adds an AxBench difference-in-means probe contrasting “into” and “from” and refits the same decoder on the same calibration states. The predictor stays fixed. The detector first responds at the preposition. The prediction uses the final token's contextual state. Select **cup** or **pot** to inspect that attribution map.

On the first prefix with two probes, expand **When the writer invents a preference**. The earlier writer said “tea” broke the tie, even though its readers reported equal contributions. This is a separate error from the missing direction probe. In a [separate reader trial](../examples/web/word-reader-trial.json), the first reader claimed that Pouring supported both options equally and also favored the first one. The writer repeated that contradiction. The saved responses illustrate individual calls, without estimating how often an agent fails.

Run `python scripts/record_agents.py /tmp/cx-v2.gguf --method words` in the local model environment to regenerate the main replays. The earlier prompt trial is archived separately in `examples/web/word-trial.json`. Rebuild with `uv run python scripts/build_explorer.py`.

### Eight combinations of prediction, recovery and verbalization

[Open the comparison](../build/legacy/index.html#view=states). Each story names a source and destination, so the requested word has a definite answer. The tea and mail questions ask for the destination. The file question asks for the source. These controlled tasks share the toy model above. Action, object and direction tokens map to the same three channels across vocabularies. All other words map to a neutral token, so swapping the names in the story reverses the label while leaving the prediction unchanged.

Read the concept summary first, then compare it with the recorded writer. Expand **What the agent saw** to trace the writer’s statements to individual readers. **Full CXAI output** gives both score calculations and the concepts for each candidate. Try switching from **Detector response** to **Attribution**. The first map peaks at a cue such as “poured”. The second assigns the contribution to the last token state, where the model reads out its score.

Each link encodes three checks in order. Start at [111](../build/legacy/index.html#view=states&story=tea&state=111) and change one at a time.

- [011](../build/legacy/index.html#view=states&story=tea&state=011) swaps the facts. Both the extended AxBench method and the writer faithfully explain the model’s wrong answer.
- [101](../build/legacy/index.html#view=states&story=tea&state=101) omits Direction. The writer describes the method’s tie accurately, even though the predictor prefers cup.
- [110](../build/legacy/index.html#view=states&story=tea&state=110) keeps every term but changes the writer prompt. The writer denies the two-point gap.

The model check compares the top candidate with the specified answer. Recovery checks both scores within numerical tolerance. The writer labels are editorial judgments on individual Qwen3-VL 2B recordings. Each mistaken statement has a numerical explanation. We selected contrasting prompts, retaining the raw outputs in `examples/web/language-states.json`. Identical reader evidence reuses the same recordings across swapped stories. The 24 combinations use 12 distinct writer responses and do not measure error rates.

## Naming concepts from examples

In **Extended** on both Kandinsky tasks and on the ICE and MCD vehicle examples, choose how to name the blocks. **Provided** uses the example’s labels. The other options generate candidate names from a fixed dictionary and reference set.

- **Presence** ranks inputs by bounded concept presence and highlights regions using the concept localization. These components are shared across targets.
- **Attribution** fixes a prediction target, ranks inputs by absolute attribution and takes the sign of the strongest localized example. Only examples and regions of that sign contribute. A tie favors positive attribution. This describes what supports or opposes that target, so the name can change with the target.

On **Count triangles**, Presence uses six examples per concept for ICE, MCD, ACE and CRAFT. We rank 48 reference images by the extended method’s presence score and take at most one image per paired layout. Each crop shows the whole quadrant with the most concept-map weight on nonwhite pixels. This rule relies on the scene geometry. It never uses the object annotations. Each cropped image is described independently. Identical pixel inputs and prompts share cached responses.

A color and shape must occur together in at least four of six answers to become a joint label. Otherwise we keep the majority shape, then the majority color if only that is supported. “Mixed shapes” means there is no majority descriptor. The vote uses a small color and shape vocabulary. It measures agreement across the selected examples, not accuracy or the probability of an object being present. For example, the [green triangle concept](../build/legacy/index.html#dataset=triangles&method=craft&input=t123&route=presence&coverage=100) contributes to the score on an image containing a green circle. The concept labels are fixed across test inputs.

For the drawings, compare **Wide view** with **Close-ups**. Wide view shows the highest-presence drawing with a pink box around the half-peak region and a crop with nine additional pixels of context. The same part can get a different name under ICE and MCD because their maps differ. The supplied part names remain available under **Provided**.

The original close-ups and attribution strips use up to three examples. Crops center on pixels reaching half the peak weight. The surrounding context fades. The vehicle panels include a pink outline on a grayscale overview to locate small parts. The shape panels show only the crops. For the two photographs we describe each crop independently and separate distinct descriptions with a slash. A slash signals disagreement across references, so avoid treating the result as one shared visual feature.

The naming call sees no previous labels, scores or prediction targets. Blocks without examples keep their ID. Try the pedals on the bicycle. They are present but contribute zero to both scores, so attribution has no evidence to name them. The original ICE close-up call guesses “wheel hub.” The motorcycle attribution call mistakes the helmet for a headlight. These [recorded guesses](../examples/web/names.json) are uncorrected.

## Use your own realization

```python
from cxai.agents import verbalize
from cxai_demos.datasets import vehicles
from cxai_demos.vehicle_instances import extend_vehicle_ice, vehicle_ice

method = extend_vehicle_ice(vehicle_ice(1))
run = verbalize(method, vehicles.dataset()["x3"],
                names=vehicles.CONCEPTS, target="Motorcycle", coverage=0.75)
print(run["summary"])
print(run["stages"], run["synthesis"])
```

Pass `agent=LocalAgent(path)` from `cxai_demos.language_agent` for fresh calls. A custom agent takes a question and a tuple of input strings and returns text. Use `positions` for ordered token or node names. Maps use concepts on the last axis. Structured attributions have no default scalar interpretation.

To derive labels in Python, pass a function that names one block from its reference examples. Each example exposes a key, a score and the spatial weights on the input grid. Here the vehicle inputs are already RGB display images.

```python
from cxai.agents import name_concepts
from cxai_demos.language_agent import VisualNamer
from cxai_demos.visual_naming import panel

images = vehicles.dataset()
vision = VisualNamer("/tmp/cx-v2.gguf", "/tmp/cx-v2-proj.gguf")
names = name_concepts(method, images, lambda group: vision([panel(images, group)]),
                      route="attribution", top_k=3)
run = verbalize(method, images["x3"], names=names, target="Motorcycle")
print(run["summary"])
```

## Relevance coverage

The slider appears for the catalogue’s reference sum. If the signed attributions are $a_i$, the recovered score is $b + \sum_i a_i$. For selection, the REL rule assigns each concept the share $|a_i| / \sum_j |a_j|$. The method's own relevance stays visible in the comparison table.

Choose a coverage $p$ in $(0,1]$ (default 0.95). Keep the largest shares until their sum reaches $p$. This gives a smallest qualifying set $S$, breaking ties by block order. When all terms vanish, all shares are zero and the selection is empty. At full coverage every nonzero term is kept.

The **score change** is the absolute difference between recovery with all terms and recovery with only the selected terms. The reference stays fixed. The **upper bound** sums the omitted magnitudes.

$$
\left|\sum_{i\notin S} a_i\right|
\le \sum_{i\notin S}|a_i|
\le (1-p)\sum_i |a_i|.
$$

The bound decreases or stays constant as coverage increases. The actual change can increase when omitted terms cancel. Try the [red triangle example](../build/legacy/index.html#dataset=kandinsky&input=k4&target=Red+triangle&coverage=90) at 90% and 95%. The bound drops from 0.662 to 0.271 while the change rises from 0.121 to 0.271.

This guarantee concerns omission from the recovered score. It says nothing about agreement with the original prediction or the accuracy of generated names and text. Agents never receive the prediction scores. Saved runs cover each distinct prefix of the ranked concepts. In live mode, adjust coverage to preview the selection, then click **Verbalize** to run just those calls.

## How the calls compose

Inspired by the separation of tasks in [LLEXICORP](https://arxiv.org/abs/2511.02720), each call starts with a fresh context. The agents have no access to the predictor, its target name, the original prediction, the induced prediction or the recovered score.

1. For a scalar reference sum, select concepts by relative magnitude at the requested coverage. Other rules use up to two nonzero concepts ranked by relevance, falling back to absolute attribution, localized evidence or detection scores. Ties follow block order.
2. Give each reader one name and the strongest spatial cue available, preferring attribution, then relevance, then concept localization. Image locations use a 3 × 3 grid. Text and graph locations use tokens and nodes.
3. For an additive explanation, each reader also gets the direction and magnitude of its term. A writer sees only the reader responses and describes which terms reinforce or offset each other. A lone observation passes through directly. Older recordings group readers by sign and describe locations only. Their original prompts remain visible.
4. Python computes the increases, decreases, reference and omitted terms separately. **Concept summary** lists the selected names and signed values even when the writer makes an arithmetic mistake. Each selected block counts once, regardless of how many peaks its map has.

Expand a stage to inspect the exact prompt, evidence and output. There is no verifier. Errors in naming can propagate to the final explanation.

## Counting triangles

Open [the paired scenes](../build/legacy/index.html#dataset=triangles&method=ice). Each thumbnail opens a test scene, and its number counts the full group. Change only the diamond color. The comparison above the summary uses every attribution and the classifier bias. **Relevance coverage** changes which terms the summary discusses. It does not change the comparison.

The counting examples start with attribution-based names. The vision model names each strip of three crops. For ICE, MCD, ACE and CRAFT the captions underneath also show separate calls on the individual crops for comparison. Only the strip name enters the reader prompt. **Provided** switches to neutral block IDs.

On the [opening ICE example](../build/legacy/index.html#dataset=triangles&method=ice&coverage=100), the recovered score has the correct sign for the task and the wrong sign for the CNN. With [MCD on the same input](../build/legacy/index.html#dataset=triangles&method=mcd&coverage=100), recovery is numerically faithful but the writer claims the positive term outweighs the three negative terms. Compare the computed totals. The saved visual name “pink triangle” is also impossible for these scenes. **Reading this replay** is an editorial note attached to the specific saved response. It never enters a prompt. Replaying a different selection or generating a fresh response can give a different interpretation.

ICE, MCD, ACE and CRAFT each have a recorded attribution example. Open [ACE](../build/legacy/index.html#dataset=triangles&method=ace) or [CRAFT](../build/legacy/index.html#dataset=triangles&method=craft) to see a reversal. Click a recovered logit to keep the input fixed while changing methods. The two region methods use the integrated gradients extension for recovery. ACE also uses a fitted decoder. Switch to **Original** to inspect the sensitivity measures separately. Other examples use the rule baseline offline or fresh calls on the local server. The agents see neither the triangle count nor the model decision. [Experiment details](../experiments/README.md#counting-triangles-with-a-color-shortcut).

### Two ways to recover the same score

[Open CRP on scene t70](../build/legacy/index.html#dataset=triangles&method=crp&input=t70&coverage=50). With one triangle, the correct answer is no. ICE recovers +1.152, reversing the CNN decision. MCD gives +0.523 before the residual and −0.202 after it. CRP splits that same −0.202 across 24 channels and a bias. At 50% coverage the eight largest absolute terms and the bias give +2.736. The omitted terms contribute −2.938. Try all 24 channels.

CRP uses a saved visual guess per channel and a rule summary offline. Use the local server for fresh calls. On this layer the signed attribution field for a channel is a constant multiple of its propagated activation field. The two naming routes select the same crops. Repeated names can describe distinct channels, including channels with opposite signs.

## Kandinsky-style patterns

Select **Kandinsky patterns → Shape CNN → ICE → Extended** and the last shape thumbnail. The CNN scores two rules independently. Expand **Test results** for the held-out comparison. Switch between presence and attribution for blocks 2 and 3, then compare the visual names with the highlighted shapes. The [experiment notes](../experiments/README.md#kandinsky-style-concept-naming) give training details and the results of a second prompt on the same images.

### MCD on the two datasets

On vehicles the three fitted ICE rays span the first three feature channels. MCD projects onto the three corresponding one-dimensional subspaces. The remaining orthogonal direction is the basket channel. This controlled comparison uses the same fitted directions for both methods.

On Kandinsky patterns MCD learns four two-dimensional subspaces from the training images. The fifth block contains everything outside their joint span. It may combine multiple visual properties. For both datasets the extended presence is the largest pixel value of the component norm transformed by the bounded activation. Attribution naming uses the signed class contribution instead. The **Provided** option uses block indices and marks the residual on the shape model. In this run all five presence panels elicited variants of “red triangle”. Inspect the target-specific panels under **Attribution** to see how different blocks can receive the same name. The block numbers always refer to the fitted subspaces and residual, regardless of the proposed names.

## ICE examples

The [recorded runs](../examples/web/recordings.json) used [Qwen3-VL 2B Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF), greedy decoding and llama-cpp-python 0.3.38 on four vehicle drawings, two photographs and the fourth shape scene, with two targets per input.

For the photographs we fitted a shared four-component nonnegative dictionary to the last convolutional features of ImageNet-pretrained ResNet-50 (V1) on both photographs. We explain each image's two highest logits in sample. Presence is mask coverage here and maximum mask value on the vehicle drawings. The photographs are illustrative, with no held-out accuracy estimate.

| Image | Target | Original logit | Recovered logit |
| --- | --- | ---: | ---: |
| Palace | palace | 12.524 | 12.208 |
| Palace | boathouse | 11.620 | 11.568 |
| Flower | honeycomb | 14.707 | 15.233 |
| Flower | ear | 8.861 | 8.512 |

The sample photographs from scikit-learn are [China](https://www.flickr.com/photos/danielbuechele/6061409035/) by danielbuechele and [Flower](https://www.flickr.com/photos/vultilion/6056698931/) by vultilion, both [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The explorer shows resized center crops and tinted overlays.

To regenerate the photos, run `python scripts/fit_photos.py` with the project and a matching torchvision installation. To regenerate visual names, run `python scripts/name_concepts.py /tmp/cx-v2.gguf /tmp/cx-v2-proj.gguf` with torchvision and llama-cpp-python installed. To replace the recorded text traces, run `python scripts/record_agents.py /path/to/model.gguf` with the local inference dependency installed. Finally run `uv run python scripts/build_explorer.py`. The latter needs neither optional dependency. Re-record if the evidence changes.


The following commands regenerate the naming evidence and replays from the packaged examples, then rebuild the page. The counting CNN is fitted again with fixed seeds. The guided examples are selected demonstrations. Their raw reader and writer outputs are saved alongside the evidence. The earlier three-crop trials retain their historical prompts. Regenerating a trial can change the wording, so check the accompanying observations before publishing new replays.

```sh
python scripts/vehicle_context.py --vision /tmp/cx-v2.gguf /tmp/cx-v2-proj.gguf
python scripts/representatives.py --vision /tmp/cx-v2.gguf /tmp/cx-v2-proj.gguf
python scripts/record_highlights.py /tmp/cx-v2.gguf
python scripts/build_explorer.py
```

The original dataset scripts are `triangle_count.py`, `kandinsky.py`, `name_concepts.py` and `record_agents.py` in `scripts/`.

### Comparing agent prompts

On the vehicle drawings with provided names, **Qwen · locations replay** uses the earlier readers and groups responses by sign. **Qwen · numbers replay** gives readers the individual signed terms as well. In the motorcycle explanation for the bicycle with a helmet, the latter writer assigns invented values to the two wheel locations. The reader had only one wheel attribution. Both trials preserve their raw inputs and outputs. The displayed calculation always uses the CXAI values.

The [guided image recordings](../examples/web/recordings-highlights.json) include 84 selections across 32 input, method and target combinations. Coverage settings can select the same terms, and identical prompts can share a response. These recordings illustrate failure modes and do not estimate how often a model succeeds.
