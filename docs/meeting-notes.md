# Meeting with Andreas Holzinger

[Start the presentation](meeting.html) · [Go to the demonstration](meeting.html#demo/pairs/balanced/cbm/purple) · [Conclusion and future work](meeting.html#10) · [PDF slides](meeting.pdf)

Open the downloaded meeting HTML in a browser and press F11. It contains the slides, demo, images and recorded replies in one file. No server is needed. If presenting the PDF, keep the [standalone demo](demo.html) open in another tab. The button on slide 9 of the PDF opens the public demo and requires an internet connection.

Allow about three minutes for slides 1–9 and five minutes for the demo. Leave the rest for discussion. Advance from slide 9 to enter the demo. Keys **1–7** select examples and **E** opens the evidence. **Escape** closes the evidence. Press **Escape** again or click **Conclusion** to go straight to slide 10.

## Opening and recap

**1.** “Last time we showed you LLEXICORP. We left with two questions. Could the same idea work beyond one explanation method? And how would we know if it actually helped someone understand a model? We have made progress on the first. We would like to design the evaluation with you.”

**2–3.** Ask “Is this really a human-understandable explanation?” Pause, then point to the fifth heatmap. The red region identifies a location. The examples on the right are the clues a person has to use to name the concept. The five percentages are normalized within the displayed set.

**4.** The cassette tapes and birdhouses suggest circular openings. Point to the eye. This is how LLEXICORP interpreted a recurring pattern in this particular image.

**5.** Pause for the audience to read the abridged summary from the original presentation. The 86.11% is the classifier’s confidence in its prediction. The percentages on slide 3 describe relative relevance. They answer different questions.

**6.** LLEXICORP worked with one method on images. A fluent response could still add a claim that the method never made.

## Technical progress

**7.** A representation might be a vector of activations. A presence score summarizes whether the concept appears. Relevance asks how much it matters here. An attribution can point in either direction. A method can supply some of these components and leave others open.

**8.** “Since September, we’ve expanded the mathematical framework. Across 39 methods from 36 papers, we looked at what they have in common and where they differ. What does each method represent? How does that relate to the prediction? How much does the user actually see? We proved new results about how closely explanations reflect model predictions. Once we know which assumptions a guarantee depends on, we can see which other methods it covers. We’re preparing the paper for resubmission.”

## Slide 9, demo of the revised framework

“We started with one method on images. The same workflow now handles several methods and both images and text. We can inspect what each agent received and what it passed on.”

Select **Open demo**.

## Kandinsky walkthrough

“Both triangles are blue, so the correct answer is Yes. We’ll compare two classifiers. Can we tell from the agent’s explanation whether they learned the same rule?”

The audience sees the classifier’s prediction alongside the explanation. The agent only sees what the explanation method provides.

“Each image has two triangles, a diamond and a green circle. They can appear in any order on the grid. If both triangles are red or both are blue, the answer is Yes. If one is red and one is blue, the answer is No.” The classifier outputs one logit for Yes. A positive logit gives Yes, and zero or a negative logit gives No. The contributions are in logit units.

All seven stops use Kandinsky patterns. “Good” and “Bad” refer to accuracy across the test set. Even the bad model can give a correct answer. Ask the audience to predict what each change will do before opening **Show evidence** with **E**. Start on **Concepts** to see the highlighted regions and contributions. **Agent steps** shows how the agents named, read and summarized the evidence. **Model tests** shows what happens when you change one shape’s color.

| Key | Change | What to notice |
|---|---|---|
| [1](meeting.html#demo/pairs/balanced/cbm/purple) | Good model, matching blue triangles. | A correct Yes. The concepts recover +1.924 and the writer reports both contributions accurately. The two diamond colors both contribute +0.332, so swapping them has no effect. |
| [2](meeting.html#demo/pairs/balanced/cbm/mixed-orange) | Good model, one red and one blue triangle. | A correct No. The pair lowers the Yes score by 2.520 and the diamond adds 0.332. The writer correctly reports the total of −2.188. |
| [3](meeting.html#demo/pairs/balanced/cbm/mixed-orange/prompt-b) | Change only the writer prompt. Ask whether both explanations can be right. | The writer still says No, but now repeats +0.332 for both concepts and says both favor No. Open **Agent steps**. Both readers gave the right numbers. |
| [4](meeting.html#demo/pairs/biased/cbm/red-orange) | Bad model, matching red triangles and an orange diamond. | A correct Yes. The concepts recover +2.598 and the agent reports them accurately. The orange diamond contributes twice as much as the pair. Ask what will happen if it turns purple. |
| [5](meeting.html#demo/pairs/biased/cbm/red-purple) | Change only the diamond. | An incorrect No. The score is −0.543 although the triangles still match. The method and agent faithfully explain a wrong prediction. Open **Model tests** to see the shortcut. |
| [6](meeting.html#demo/pairs/biased/ice/red-purple) | Keep the bad model and the same drawing. Switch to ICE. | The agent sees only the red triangle pair (+0.866). Its evidence favors Yes. The missing purple diamond (−1.409) explains why the model actually says No. |
| [7](meeting.html#demo/pairs/balanced/ice/purple) | Return to the image and good model from **1**. Change only the explanation method to ICE. | ICE still favors Yes, but only recovers +1.592 of +1.924. A correct answer can hide missing evidence. |

**Writer comparison.** Steps 2 and 3 use the same language model, reader replies and total. Prompt A asks the writer to preserve each signed value and describe how it changes the Yes score. Prompt B asks which answer each concept supports. Inspect both prompts under **Agent steps**. These selected responses illustrate a possible error, without establishing which prompt usually works better.

**Optional comparison.** Switch to ICE with the mixed pair. Only the orange diamond contributes, so the explanation now favors Yes. With a purple diamond, ICE recognizes neither concept and the agent gets no evidence.

The good model trained on balanced data. The bad model saw only orange diamonds with matching triangles and purple diamonds with mismatches. The paired test establishes whether the decision depends on diamond color. It cannot establish the model’s full reasoning on arbitrary inputs.

If asked, the Kandinsky-style classifier has a trained tile detector. We split each concept’s relative importance evenly over its detected tiles, an illustrative extension. Each pair counts once. ICE was fitted on matching scenes with orange diamonds. This limitation belongs to this fit. Changing the diamond flipped 256 of 256 held-out decisions of the biased classifier and none of the balanced classifier’s decisions. Model accuracy was 256/512 and 512/512 respectively. These are controlled interventions. The hand-picked agent replies give no estimate of error frequency.

## Slide 10, conclusion and future work

“The method can lose information about a prediction when it represents the input through concepts. It can also retain information in those representations and leave it out of the explanation it gives the agent. Our framework lets us distinguish the two.”

“Think back to the fifth heatmap. We called the concept ‘circular holes or openings’. That phrase is easy to understand. But is that what the detector responds to across images, or just what we noticed in the examples?”

“Even with a good name, two questions remain. How do we measure whether the agent faithfully conveys the evidence it received? And how do we know whether the explanation helps someone decide when to rely on the model?”

## Background for questions

**Vehicle drawings.** For an optional comparison, open [the basket example](meeting.html#demo/vehicles/parts/ice/x3) and switch between ICE, MCD, TCAV, CRP and CBM logits. All five use the same vehicle classifier. Its bicycle logit is 5. ICE and the extended TCAV example recover 3, while MCD, CRP and the extended CBM recover 5. Open **Show evidence** to see where the extra two points come from. The remaining 24 illustrative methods use other classifier configurations. Their scores need not be comparable.

The drawings use supplied labels. The five shared-classifier examples replay recorded replies. The other methods show computed summaries offline. With the local server, choose **Show evidence** and **Run local agent** to inspect a fresh response and its inputs. A new run replaces the visible reply and reader reports for that example. The language model can misstate numbers or invent details.

**Generality.** The generalization is a shared description of evidence. A concept bottleneck uses explicit concepts in the prediction. ICE learns a dictionary after training. Text gives us word positions instead of image regions. Different methods require adapters and sometimes different prompts. The text demonstration uses a controlled predictor, so we know exactly what it remembers. We have not established generality across arbitrary language models.

**Evaluation.** Start by asking whether the model solved the task. Then check the arithmetic, the concepts and the reasoning separately. The sum is invariant to renaming the concepts. Checking a name requires evidence about what the detector responds to, including examples where the proposed property changes.

**Agent inputs.** The agent has no query access to the predictor, original score or answer key. A method can supply enough information to reconstruct the score. That is precisely what we want to test. We record separate prompts and replies. The image example uses a visual naming call, one reader per contributing concept and a writer. Text uses existing names, one reader per concept and a writer comparing two anonymous options.

Model correctness concerns the current image. The diamond check asks whether the answer stays fixed across each pair of test images. Score recovery means the sum including the starting value equals the classifier’s Yes logit up to rounding. Agent support asks whether the claims follow from the evidence the agent received. This last judgment is qualitative. A correct sum cannot establish that the concept labels are valid, that the model used the intended rule or that the writer interpreted the evidence correctly.

In **6**, ask whether the agent can explain the negative score from the evidence it receives. Open **Model tests** to see how changing the diamond affects the model. The writer never sees those additional tests.

## Sources and rehearsal

The recap follows the original RationAI Beamer talk in explain-alphailp, slides 1–8. The [Beamer source](../examples/web/meeting/meeting.tex) and [demo builder](../scripts/meeting.py) are editable. Inspect the [color intervention](../examples/web/pairs.json), [blue pair calls](../examples/web/talk/agents.json), [red and mixed pair calls](../examples/web/meeting/patterns.json), [word comparisons](../examples/web/recordings-words.json) and [digits](../examples/web/sums.json).

Rebuild from the repository root with `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python scripts/meeting.py` using pdfLaTeX and Poppler. The two threads match the setting used to record the classifier scores. For optional [live calls](verbalization.md), start the local server and open [the meeting](http://127.0.0.1:8765/meeting.html). Use recorded replies during the presentation. They preserve the comparison and avoid inference delays.
