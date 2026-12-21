"""Render and describe localized signals without concept names or predictions."""

from base64 import b64decode, b64encode
from io import BytesIO

import numpy as np
from PIL import Image

IMAGE_PROMPT = (
    "What is shown in full color? Ignore faint gray shapes. "
    "Answer with a single short noun phrase including color and object. "
    "Use at most eight words. If uncertain, say unclear."
)
TEXT_PROMPT = (
    "Read the passage. Quote the highlighted words and describe what they refer to "
    "in one short phrase. If unclear, say unclear."
)


GRADED_PROMPT = (
    "Name only the highlighted object or part in color. Ignore faded grayscale details. "
    "Give the object name in up to three words. Do not count or describe positions."
)
IMAGE_CLAUSE_PROMPT = (
    "Describe the visible foreground. Count separate objects. Include colors or digits when visible. "
    "Reply with one short clause starting with 'where'. "
    "Use 'where a ... appears' or 'where two ... appear'. If uncertain, say unclear."
)
TEXT_CLAUSE_PROMPT = (
    "Copy a short phrase from this passage ending at the bracketed word. "
    "Include one or two preceding words. Return only the exact words without brackets. "
    "Do not continue the passage."
)


def render_localized(signal, field, *, clause=False, context=False):
    """Render only an input and a field. No concept ID, score, or target is sent."""
    if field is None:
        raise ValueError("Missing localization")
    a = np.asarray(field, dtype=float)
    if a.size == 0 or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("Expected a nonempty nonnegative localization")
    if isinstance(signal, list) and a.shape != (len(signal),):
        raise ValueError("Expected one localization value per token")
    if not isinstance(signal, list) and a.ndim != 2:
        raise ValueError("An image localization must be a two-dimensional array")
    if a.max() == 0:
        return {"observation": "No location highlighted."}
    if a.min() == a.max():
        return {"observation": "Uniform map. No region stands out."}
    if isinstance(signal, list):
        text = " ".join(
            "[" + word + "]" if v == a.max() else word
            for word, v in zip(signal, a, strict=True)
        )
        return dict(text=text)
    image = Image.open(BytesIO(b64decode(signal.split(",")[1]))).convert("RGB")
    # A binary support mask rules out background pixels. With graded
    # relevance preserve relative intensities and some grayscale context.
    graded = context and bool(np.any((a > 0) & (a < a.max())))
    dark = np.asarray(image).mean() < 128
    neutral = Image.new("L", image.size, "black" if dark else "white")
    if graded:
        opacity = np.rint(255 * (a / a.max())).astype("uint8")
        background = Image.blend(neutral, image.convert("L"), 0.2)
    else:
        opacity = (a >= (a.max() + a.min()) / 2).astype("uint8") * 255
        background = (
            neutral
            if dark or clause
            else image.convert("L").point(lambda x: 230 + x * 0.09)
        )
    mask = Image.fromarray(opacity).resize(image.size, Image.Resampling.NEAREST)
    view = Image.composite(image, background.convert("RGB"), mask)
    minimum = 256 if graded else 160
    if max(view.size) < minimum:
        view = view.resize(
            tuple(max(1, round(d * minimum / max(view.size))) for d in view.size),
            Image.Resampling.NEAREST,
        )
    buf = BytesIO()
    view.save(buf, format="PNG")
    return dict(
        overlay="graded" if graded else "isolated",
        image="data:image/png;base64," + b64encode(buf.getvalue()).decode(),
    )


def localized(signal, field, *, clause=False, context=False):
    """Attach the comparison profiles' prompts to the same rendered signals."""
    view = render_localized(signal, field, clause=clause, context=context)
    if "text" in view:
        return dict(
            prompt=TEXT_CLAUSE_PROMPT if clause else TEXT_PROMPT,
            text="Peak words in brackets: " + view["text"],
        )
    if "image" in view:
        prompt = IMAGE_CLAUSE_PROMPT if clause else IMAGE_PROMPT
        if view.pop("overlay") == "graded":
            prompt = GRADED_PROMPT
        return dict(prompt=prompt, **view)
    return view


def observe(evidence, vision, language):
    """The observer never receives a concept label, a target or a score."""
    if "observation" in evidence:
        return evidence
    if "image" in evidence:
        reply = vision(evidence["prompt"], evidence["image"])
    else:
        reply = language(evidence["prompt"], (evidence["text"],))
    return dict(evidence, observation=reply)


def observe_relevance(signal, field, vision, language, *, context=False):
    """Describe the highlighted input or anchor a quoted phrase at a peak token."""
    view = observe(
        localized(signal, field, clause=True, context=context), vision, language
    )
    if "image" in view:
        # The original is a UI reference, never a second observer input.
        return dict(
            view,
            original=signal,
            overlay="graded" if view["prompt"] == GRADED_PROMPT else "isolated",
        )
    if "text" not in view:
        return view
    raw = view["observation"]
    words = raw.strip().strip('“”". ').replace("[", "").replace("]", "").split()
    peaks = np.flatnonzero(np.asarray(field) == np.max(field))
    if len(peaks) == 1 and len(words) >= 2:
        end = int(peaks[0]) + 1
        context = signal[max(0, end - len(words)) : end]
        if " ".join(context).casefold() == " ".join(words).casefold():
            clause = f'where the phrase “{" ".join(context[-3:])}” ends'
            return dict(view, reply=raw, observation=clause)
    return dict(view, reply=raw, observation="unclear")


def observe_pair(signal, concept_map, relevance_map, vision, language):
    """Observe the two views independently, reusing a reply for identical inputs."""
    concept_view = localized(signal, concept_map)
    relevance_view = localized(signal, relevance_map)
    concept = observe(concept_view, vision, language)
    if concept_view == relevance_view:
        return concept, concept
    return concept, observe(relevance_view, vision, language)
