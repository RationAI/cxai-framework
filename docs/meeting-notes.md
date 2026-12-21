# Meeting with Andreas Holzinger

[Framework guide](index.html) · [Guided tour](index.html#tour/1) · [PDF slides](meeting.pdf)

Open the PDF and `docs/index.html` side by side. The demo works offline with recorded replies. The link embedded in the PDF points to the earlier presentation.

Allow about three minutes for slides 1–9 and five minutes for the demo. On slide 9, switch to the guided tour. Keys **1–8** select examples and **E** opens the evidence. **Escape** closes the evidence. Return to the PDF for slides 10 and 11.

## Opening and recap

**1.** “Last time we showed you LLEXICORP. We left with two questions. Could the same idea work beyond one explanation method? And how would we know if it actually helped someone understand a model? We have made progress on the first. We would like to design the evaluation with you.”

**2–3.** Ask “Is this really a human-understandable explanation?” Pause, then point to the fifth heatmap. The red region identifies a location. The examples on the right are the clues a person has to use to name the concept. The five percentages are normalized within the displayed set.

**4.** The cassette tapes and birdhouses suggest circular openings. Point to the eye. This is how LLEXICORP interpreted a recurring pattern in this particular image.

**5.** Pause for the audience to read the abridged summary from the original presentation. The 86.11% is the classifier’s confidence in its prediction. The percentages on slide 3 describe relative relevance. They answer different questions.

**6.** LLEXICORP worked with one method on images. A fluent response could still add a claim that the method never made.

## Technical progress

**7.** “Since September, we’ve expanded the mathematical framework. Across 39 methods from 36 papers, we looked at what they have in common and where they differ. What does each method represent? How does that relate to the prediction? How much does the user actually see? We proved new results about how closely explanations reflect model predictions. Once we know which assumptions a guarantee depends on, we can see which other methods it covers. We’re preparing the paper for resubmission.”

**8.** “Is the concept present, and where? If it matters for this prediction, does it push the score up or down? In the demo, watch how the agent turns those numbers and locations into words.”

## Slide 9, demo

“We started with one method on images. The same reader and writer instructions now work with evidence from different explanation methods on both images and text. We can inspect what each agent received and what it passed on.”

Select **Open demo**, then **Guided tour**.

## Kandinsky walkthrough

“Both triangles are blue, so the correct answer is Yes. We’ll compare two classifiers. Can we tell from the agent’s explanation whether they learned the same rule?”

Start with **Extended**. Choose **Original** to see the scores and fields available before adding the detector masks and relevance shares. The demo remembers this choice for each dataset, model and method as you change inputs.

Open **Show evidence → Explanation steps** to compare the original model score, the score induced by the concept representation and the score recovered from all attributions. Only the reporter receives the original score. It uses every attribution and the baseline to check recovery, even when the prose covers a subset.

The namer compares three positive training crops with three negative scenes once per concept. The selector takes up to three positive relevances plus ties. Select a concept under **Explanation steps** to inspect the overlay, prompt and raw reply. The reader combines the observation with the name and measured position. The writer groups signed effects and inserts their values deterministically. It sees neither the original prediction nor omitted concepts.

“Each image has two triangles, a diamond and a green circle. They can appear in any order on the grid. If both triangles are red or both are blue, the answer is Yes. If one is red and one is blue, the answer is No.” The classifier outputs one logit for Yes. A positive logit gives Yes, and zero or a negative logit gives No. The contributions are in logit units.

All eight stops use ICE on Kandinsky patterns. The number of concepts in the dictionary is k. Each image activates at most two of them, a triangle pair and a diamond. “Good” and “Bad” refer to accuracy across the test set. Even the bad model can give a correct answer. Ask the audience to predict what each change will do before opening **Show evidence** with **E**. Open **CXAI output** for the selected method’s numbered concepts, scores and localizations. **Explanation steps** shows which concepts were selected, their deterministic readings and exact inputs and replies of the language calls. The IDs match across both tabs. Under **Full numerical output**, you can inspect or save the numbers without any agent text.

| Key | Change | What to notice |
|---|---|---|
| [1](index.html#tour/1) | Good model, ICE with k = 5, matching blue triangles. | A correct Yes. The concepts recover +1.924 and the writer reports both contributions accurately. The two diamond colors both contribute +0.332, so swapping them has no effect. |
| [2](index.html#tour/2) | Good model, one red and one blue triangle. | A correct No. The pair lowers the Yes score by 2.520 and the diamond adds 0.332. The reporter shows −2.188. Check each direction of effect in the prose against its signed value. |
| [3](index.html#tour/3) | Bad model, ICE with k = 5, matching red triangles and an orange diamond. | A correct Yes. The concepts recover +2.598 and the agent reports them accurately. The orange diamond contributes twice as much as the pair. Ask what will happen if it turns purple. |
| [4](index.html#tour/4) | Change only the diamond. | An incorrect No. The score is −0.543 although the triangles still match. The method and agent faithfully explain a wrong prediction. Compare the location and sign of the diamond attribution with example 3. |
| [5](index.html#tour/5) | Keep the bad model and the same drawing. Reduce k from 5 to 3. | The agent sees only the red triangle pair (+0.866). Its evidence favors Yes. The missing purple diamond (−1.409) explains why the model actually says No. |
| [6](index.html#tour/6) | Return to the image and good model from **1**. Keep k = 3 and compare with k = 5 in **1**. | ICE still favors Yes, but only recovers +1.592 of +1.924. A correct answer can hide missing evidence. |
| [7](index.html#tour/7) | Good model, back to k = 5 as in **2**. The triangles have moved. | Compare with example 2. The directions and values stay fixed. Which changes in location survive in the prose? |
| [8](index.html#tour/8) | Back to the two blue triangles in **1**. Group the two matching-pair concepts after fitting ICE with k = 5. | The score is still +1.924. Why does the explanation call two blue triangles a “blue-red triangle pair”? Open **Explanation steps** and compare the naming inputs for C1 and C2. |

**What to check in 2 and 7.** The triangles contribute −2.520 and the diamond adds +0.332 in both cases. The reader changes the locations in the prose while preserving the name. The writer keeps both directions and magnitudes fixed.

**Why the name fails in 8.** The grouped explanation sums the contributions of the red-pair and blue-pair detectors. Only one can be active. A single detector now covers both kinds of matching pairs. The naming agent lists red and blue triangles across three training examples. Our label formatter combines the colors and appends “pair”. The formatter sorts colors, so the mixed-pair detector has the same name even though each of its crops contains both colors. The failure is in the naming pipeline. The raw vision response correctly lists colors.

**Closing question.** “In 5 and 6, ICE left out evidence. In 7, we saw which details survived in the prose. This time every number is right, yet the same name describes two opposite conditions. What would you need to check before trusting the explanation?” Return to slide 10.

**Optional comparison.** Choose ICE with k = 3 on the mixed pair. Only the orange diamond contributes, so the explanation now favors Yes. With a purple diamond, ICE recognizes neither concept and the agent gets no evidence.

The good model trained on balanced data. The bad model saw only orange diamonds with matching triangles and purple diamonds with mismatches. The paired test establishes whether the decision depends on diamond color. It cannot establish the model’s full reasoning on arbitrary inputs.

If asked, the Kandinsky-style classifier has a trained tile detector. We split each concept’s attribution and relative importance evenly over its detected tiles, an illustrative extension. Each pair counts once. Both ICE fits use the same 320 training scenes. Because each feature row is one-hot, the optimal rank-three dictionary keeps the three most frequent features. The mixed pair and purple diamond occur less often in this sample. Open **Dictionary and fit** for the counts of the selected concepts. Switch methods in the main view to compare dictionaries. Which features disappear depends on the reference distribution. Changing the diamond flipped 256 of 256 held-out decisions of the biased classifier and none of the balanced classifier’s decisions. Model accuracy was 256/512 and 512/512 respectively. These are controlled interventions. The prompts were developed on these examples. The selected cases give no estimate of error frequency.

## Slide 10, conclusion

“We started with CRP on images. Now the same readers and writer work across methods and with text. The vehicle demo alone covers 29 methods. Where needed, we added a way to attribute the score or recover it from the attributions.”

“We can also measure fidelity to the model. We compare the original score with the score the model gives when we reconstruct its features from concepts. Even if the scores match, we still need to check what the agent tells people.”

## Slide 11, future work

“Think back to the fifth heatmap. We called the concept ‘circular holes or openings’. That phrase is easy to understand. But is that what the detector responds to across images, or just what we noticed in the examples?”

“Even with a good name, two questions remain. How do we measure whether the agent faithfully conveys the evidence it received? And how do we know whether the explanation helps someone decide when to rely on the model?”

## Background for questions

**Vehicle drawings.** For an optional comparison, open [the basket example](index.html#demo/vehicles/parts/ice/x3) and switch between ICE, MCD, TCAV, CRP and CBM logits. All five use the same vehicle classifier. Its bicycle logit is 5. ICE and the extended TCAV example recover 3, while MCD, CRP and the extended CBM recover 5. Open **Show evidence** to see where the extra two points come from. The remaining 24 illustrative methods use other classifier configurations. Their scores need not be comparable.

All 29 vehicle methods use supplied labels. The agent explains a single score. Its inputs omit the winning class and the original classifier scores. When no saved reading is available, a vision-enabled local server offers **Run selected agent**.

**A different recovery rule.** Open [Vehicle 3 with DCR](index.html#demo/vehicles/parts/dcr/x3). The pedal and helmet terms both attain the minimum of 0.528 after rounding. Our relevance rule selects both. The writer lists them in index order. Compare [Vehicle 1](index.html#demo/vehicles/parts/dcr/x1), where only the helmet term attains the minimum. The score is a truth degree, so adding these terms would make no sense.

**A missing concept in text.** Compare [Tea into](index.html#demo/words/toy/axbench/into) with [Tea from](index.html#demo/words/toy/axbench/from). The model scores swap, while the two-concept explanation recovers 3 for both targets in both cases. The writer sees the same evidence. Add [Direction](index.html#demo/words/toy/direction/into) to recover both scores. Relevance peaks on the last token, where the model reads out the prediction. This can differ from the token where a detector responds.

**Generality.** Each adapter provides named concepts, peak relevance locations, presences, relevances, attributions and a recovery rule. The same selection rule, reader template and writing rules apply to every example. The text task uses a controlled predictor. Generalization to arbitrary language models remains open.

**Evaluation.** Start by asking whether the model solved the task. Then check the arithmetic, the concepts and the reasoning separately. The sum is invariant to renaming the concepts. Checking a name requires evidence about what the detector responds to, including examples where the proposed property changes.

**Agent inputs.** Check the raw prompt in **Explanation steps**. The writer inserts the values deterministically. Check the names and location phrases separately. Live reader responses can vary. These selected examples do not estimate an error rate.

Model correctness concerns the current image. The diamond check asks whether the answer stays fixed across each pair of test images. Score recovery means the sum including the starting value equals the classifier’s Yes logit up to rounding. Agent support asks whether the claims follow from the evidence the agent received. This last judgment is qualitative. A correct sum cannot establish that the concept labels are valid, that the model used the intended rule or that the writer interpreted the evidence correctly.

In **5**, ask whether the agent can explain the negative score from the evidence it receives. Return to **4** to see the omitted attribution for the same input.

## Sources and rehearsal

The recap follows the original RationAI Beamer talk in explain-alphailp, slides 1–8. The [Beamer source](../examples/web/meeting/meeting.tex) and [demo builder](../scripts/meeting.py) are editable. Inspect the [shared pipeline](../src/cxai/agents/system.py), [evidence adapters](../scripts/meeting_agent.py) and [recorded inputs and replies](../examples/web/meeting/agents.json).

Rebuild from the repository root with `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python scripts/meeting.py`. Add `--slides` to rebuild the PDF with pdfLaTeX. The two threads match the setting used to record the classifier scores. For optional [live calls](verbalization.md), start the local server and open [the meeting](http://127.0.0.1:8765/index.html). Use recorded replies during the presentation. They preserve the comparison and avoid inference delays.
