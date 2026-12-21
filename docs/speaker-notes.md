# Can we trust the explanation?

[PDF slides](talk.pdf) · [Current demo](index.html)

These notes describe the earlier presentation. To reproduce it locally, run `uv run python scripts/presentation.py` and open `build/legacy/talk.html`.

Allow 9–10 minutes plus questions. Use the arrow keys in full screen. The HTML works offline. **Show evidence** opens the actual calls, and Escape closes them. Fresh language calls are available on the [local server](http://127.0.0.1:8765/legacy/talk.html) using the [setup instructions](verbalization.md). Use the saved responses for direct comparisons.

## Recap · 3 minutes

**1.** “Last time we wanted to turn the output of an explanation method into something a person could read. Today I want to show you a case where that works, and we can still come away with the wrong idea.”

**2.** The classifier says American chameleon. CRP gives five heatmaps and relative scores. Point to the fifth map. Ask what we would need to know to put a name to it.

**3.** Pause for a name. The marks on the cassette tapes and birdhouses suggest circular openings. In our earlier prototype, LLEXICORP, a visual agent made this interpretation for us.

**4.** These are three verbatim fragments of the same generated sentence. The map is consistent with the eye. Can we also say it is a defining feature for this species? We have no ground-truth concept name here. Invite an alternative reading.

**5.** “We had one method and two questions about faithfulness.” We can check a numerical claim about the score independently of a claim about the writer. Recovering a score alone cannot certify a concept name.

## The framework · 2 minutes

**6.** “Previously we wrote prompts around CRP. Now we specify what evidence each method provides and use the same agents across methods.” A shape can appear in the image and contribute nothing to a particular explanation.

**7.** Read left to right. The naming agent sees localized examples chosen by presence. The detector places the pair on two tiles. Its contribution counts once. Each reader gets one name, the relevance assigned to the occupied tiles and one signed contribution. The writer gets the replies, the addition rule and the arithmetic. In this experiment the bias, or starting score, is zero.

**8.** Ask for the correct answer on both images. Only the triangles matter for the task. For the first classifier the diamond perfectly predicted the training label. Ask the audience to predict what the classifier will do.

**9.** Both methods explain the same classifier. One reads the features of its concept bottleneck. Invertible Concept-based Explanations (ICE) learns a dictionary on matching examples from the biased training set. In this fit, purple and mixed pairs never occur. Different fitting examples could change that.

## One experiment · 3 minutes

**10.** Compare +1.732 with +0.866. “What if I change only the diamond?” The score is a signed sum. A positive score means Yes.

**11.** Same triangles, wrong answer. The bottleneck still recovers the score exactly. Open **Show evidence** and point to the reference crops, the two highlighted triangle tiles and the one contribution for the pair. If time permits, try **Use only the largest contribution**. The diamond carries 61.9% of the absolute contributions. The positive pair offsets it. A percentage of the signed sum would be misleading.

**12.** Keep the classifier and the image fixed. ICE has only the blue pair to report. Its recovered score is positive even though the classifier’s score is negative. The writer can faithfully repeat incomplete evidence.

**13.** Keep the image and ICE fixed. The second classifier saw both colors equally often within each label. The sign now agrees, yet the sum still misses +0.332. Ask which kind of agreement matters for a user.

## Faithfulness · 2 minutes

**14.** “Which explanation helps us diagnose the mistake?” The biased model is wrong, the bottleneck recovers its score, and the ICE reader accurately reports the one available term. Those are three separate judgments.

**15.** The writer sees only the blue triangle pair. Its account matches the evidence from ICE. The model also uses the purple diamond, which reverses the decision. Ask what the writer could infer from the pair alone.

**16.** In another run the readers were told to omit the numbers. ICE already omitted purple. Now the two writer prompts are identical. Over 256 held-out layouts, changing only the diamond flipped all 256 decisions for the biased model and none for the balanced model. Each classifier saw both colors at test time. With the common detector, the two heads scored 256/512 and 512/512 respectively.

**17.** “Can people use the explanation to anticipate the model’s next mistake?” Propose randomizing presentation format while holding the underlying evidence fixed. Ask for the next answer and confidence before revealing it. Compare accuracy and calibration. This study has yet to be run.

## If asked

The task uses generated Kandinsky-style images. A supervised convolutional detector classifies four tiles under the constraint of two triangles, one diamond and one circle. Each head trained on 512 layouts. The tile masks are our spatial extension. We split each concept’s share of absolute attribution evenly over its detected tiles. This shows where the input to the concept came from, without claiming a pixel-level causal effect. The language and vision calls use the same local Qwen3-VL 2B model with independent prompts. [Implementation and reproduction](verbalization.md)
