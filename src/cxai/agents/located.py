"""A single blind observation per concept. Only the observer handles signals."""

import re
from base64 import b64decode, b64encode
from collections.abc import Callable, Sequence
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps

from .location import peak_location
from .observation import IMAGE_CLAUSE_PROMPT, GRADED_PROMPT
from .reporting import report
from .rules import Rule, Scores, number
from .system import explain
from .selection import observation_threshold

PHOTO_PROMPT = (
    "The right photo marks part of the left photo with a pink outline. "
    "Describe only what is inside the outline and where it is. "
    'Complete "The peak is on ..." with a short phrase. If uncertain, reply unclear.'
)

DIGIT_PROMPT = (
    "Read the handwritten digit in the image. Return only the digit from 0 to 9, "
    "or unclear if uncertain."
)
TEXT_WHERE = (
    "Copy a short excerpt containing all bracketed words with nearby context. "
    "Keep the brackets, spelling and word order. Return only the excerpt."
)


def _png(image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + b64encode(buf.getvalue()).decode()


def image_evidence(signal, field, *, background="white", encoding="intensity"):
    """Keep the raw heatmap on a common scale. Render according to the map's units."""
    with Image.open(BytesIO(b64decode(signal.split(",", 1)[1]))) as image:
        original = image.convert("RGB")
    opacity = Image.fromarray(np.rint(255 * np.sqrt(field)).astype("uint8")).resize(
        original.size, Image.Resampling.NEAREST
    )
    heatmap = ImageOps.colorize(opacity, "black", "yellow", "red", midpoint=128)
    base = Image.new("RGB", original.size, background)
    minimum = 192
    if encoding == "tiles":
        # A location is a whole input tile. Keep all ties in their true colors.
        alpha = (field == field.max()).astype("uint8") * 255
        opacity = Image.fromarray(alpha).resize(original.size, Image.Resampling.NEAREST)
        minimum = 160
    elif encoding == "mass":
        # Relevance per unit area is invariant to uniform grid refinement.
        density = field.size * field
        alpha = np.rint(-255 * np.expm1(-density)).astype("uint8")
        opacity = Image.fromarray(alpha).resize(original.size, Image.Resampling.NEAREST)
        base = Image.blend(base, original.convert("L").convert("RGB"), 0.2)
        minimum = 256
    elif encoding != "intensity":
        raise ValueError("Expected tiles, mass or intensity")
    overlay = Image.composite(original, base, opacity)
    # Keep small full frames legible to a patch-based encoder.
    if max(original.size) < minimum:
        size = tuple(
            max(1, round(d * minimum / max(original.size))) for d in original.size
        )
        overlay = overlay.resize(size, Image.Resampling.NEAREST)
    return _png(heatmap), _png(overlay)


def _position(a):
    peak = peak_location(a)
    if peak == "multiple locations":
        return "at multiple locations"
    if peak in ("left", "right"):
        return "on the " + peak
    return "at the " + peak


def _photo_evidence(signal, field):
    """Keep the original for context and outline all tied maxima on a copy."""
    with Image.open(BytesIO(b64decode(signal.split(",", 1)[1]))) as image:
        original = ImageOps.contain(
            image.convert("RGB"), (320, 320), Image.Resampling.BICUBIC
        )
    w, h = original.size
    mask = Image.fromarray((field == field.max()).astype("uint8") * 255)
    mask = mask.resize(original.size, Image.Resampling.NEAREST)
    # Pad so an outline remains visible when a maximum touches the image edge.
    inner = ImageOps.expand(mask, 3).filter(ImageFilter.MinFilter(7))
    edge = ImageChops.subtract(mask, inner.crop((3, 3, w + 3, h + 3)))
    marked = original.copy()
    marked.paste("#ff007f", mask=edge)
    pair = Image.new("RGB", (2 * w + 6, h), "white")
    pair.paste(original)
    pair.paste(marked, (w + 6, 0))
    return _png(pair)


def _photo_observation(position, reply):
    """Combine the measured position with a tentative interpretation of its content."""
    phrase = reply.strip().strip('"').split(". ", 1)[0].rstrip(".")
    subject = re.sub(r"^(?:the peak is )?on +", "", phrase, flags=re.I)
    # Referring to the presentation panel alone doesn't identify any content.
    if not subject or re.fullmatch(
        r"unclear|(?:the )?(?:left|right)(?: (?:photo|picture|image|panel))?",
        subject,
        re.I,
    ):
        return position
    return f"{position}, apparently on {subject}"


def _visual_phrase(position, reply, *, tiles):
    """Filter only for form. The observer never sees the catalogue name."""
    phrase = reply.strip().rstrip(".")
    if not phrase or phrase.casefold() == "unclear":
        return position
    if tiles:
        if len(phrase.split()) <= 12 and re.fullmatch(
            r"where [^.,!?;:\n]+ appears?", phrase, re.I
        ):
            return position + ", " + phrase[0].lower() + phrase[1:]
    elif re.fullmatch(r"[\w-]+(?: [\w-]+){0,2}", phrase):
        article = "" if phrase.lower().startswith(("a ", "an ", "the ")) else "the "
        return position + ", on " + article + phrase
    return position


def observe_where(
    signal,
    field,
    *,
    vision,
    language,
    background="white",
    encoding="intensity",
    digit_slots=False,
    drawing=False,
    subwords=False,
):
    """The role, name, presence, attribution and target never enter this call."""
    a = np.asarray(field, dtype=float)
    text = isinstance(signal, list)
    if a.size == 0 or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Expected a nonempty relevance localization in [0, 1]")
    if text and a.shape != (len(signal),):
        raise ValueError("Expected one relevance value per token")
    if not text and a.ndim != 2:
        raise ValueError("Expected a two-dimensional relevance map")
    if a.min() == a.max():
        return {"observation": "No location stands out."}
    if not text:
        position = _position(a)
        if encoding == "mass" and not drawing:
            pair = _photo_evidence(signal, a)
            raw = vision(PHOTO_PROMPT, pair)
            view = dict(
                image=pair, position=position, prompt=PHOTO_PROMPT, encoding="photo"
            )
            if raw is None:
                return dict(view, observation=None)
            return dict(view, reply=raw, observation=_photo_observation(position, raw))
        heatmap, overlay = image_evidence(
            signal, a, background=background, encoding=encoding
        )
        tiles = encoding == "tiles"
        prompt = IMAGE_CLAUSE_PROMPT if tiles else GRADED_PROMPT
        if drawing:
            prompt = (
                f"What part of the drawing is highlighted {position}? Ignore faded details. "
                "Give the part name in up to three words. If uncertain, answer unclear."
            )
        # The digit-pair input guarantees one glyph per slot. Do not infer the
        # number of objects in a general image from the number of grid maxima.
        if digit_slots and tiles and np.count_nonzero(a == a.max()) == 1:
            prompt = DIGIT_PROMPT
        view = dict(
            original=signal,
            heatmap=heatmap,
            image=overlay,
            prompt=prompt,
            encoding=encoding,
            position=position,
        )
        raw = vision(prompt, overlay)
        if raw is None:
            return dict(view, observation=None)
        if prompt == DIGIT_PROMPT:
            digit = raw.strip()
            observation = position
            if re.fullmatch("[0-9]", digit):
                observation += f", where the digit resembles {digit}"
        else:
            observation = _visual_phrase(position, raw, tiles=tiles)
        return dict(view, reply=raw, observation=observation)
    peak = a.max()
    marked = np.flatnonzero(a == peak)
    # Subword tokens include their own spacing. Keep the marked span and
    # six pieces of context on each side so the model need not copy a paragraph.
    offset = max(0, int(marked[0]) - 6) if subwords else 0
    end = int(marked[-1]) + 7 if subwords else len(signal)
    pieces = list(signal[offset:end])
    if subwords and pieces[0] == "[Start]":
        pieces[0] = "⟨start⟩ "
    for i in marked - offset:
        piece = pieces[i]
        leading = piece[: len(piece) - len(piece.lstrip())] if piece.strip() else ""
        pieces[i] = leading + "[" + piece[len(leading) :] + "]"
    sep = "" if subwords else " "
    view = dict(text=sep.join(pieces).strip(), prompt=TEXT_WHERE)
    raw = language(TEXT_WHERE, (view["text"],))
    # A passage can contain literal brackets. Only accept an exact span of
    # whole tokens including every measured peak.
    reply = raw.strip()
    first, last = int(marked[0]) - offset, int(marked[-1]) - offset
    valid = any(
        sep.join(pieces[start:stop]).strip() == reply
        for start in range(first + 1)
        for stop in range(last + 1, len(pieces) + 1)
    )
    if not valid:
        # A failed quotation does not erase the observed peaks in the input.
        position = "on " + peak_location(a, tokens=signal)
        return dict(view, reply=raw, position=position, observation=position)
    return dict(view, reply=raw, observation=f"The marked text reads “{reply}”.")


def read_observation(name: str, presence: float, observation: str | None):
    """Link the observation to its catalogue name without inferring locations."""
    if not 0 <= presence <= 1:
        raise ValueError("Expected bounded presence")
    subject = f"The concept “{name}”"
    if presence == 0:
        subject += " has zero reported presence. It"
    if not observation:
        description = subject
    elif observation == "No location stands out.":
        description = f"{subject} has no distinct relevance peak."
    elif observation == "unclear":
        description = f"{subject} has no clear localization."
    elif observation.startswith(("at ", "on ")):
        description = f"{subject} is most relevant {observation}."
    else:
        description = f"{observation} {subject}"
    return dict(
        name=name,
        inputs=[
            f"Name: {name}",
            f"Presence: {number(presence)}",
            f"Observation: {observation}"
            if observation is not None
            else "No recording",
        ],
        description=description,
    )


def explain_localized(
    rule: Rule,
    original: Scores,
    names: Sequence[str],
    presence: Sequence[float],
    relevance: Sequence[float],
    attributions: Sequence[Scores],
    evidence: Callable[[int], tuple[Any, Any]],
    observer: Callable[[Any, Any], dict],
):
    """Explain using a fixed catalogue and an indexed family of localized inputs.

    The evidence provider returns (signal, relevance field) on demand. Only the
    observer sees them. The reporter alone receives the original prediction.
    """
    if (
        not len(names)
        or len({len(v) for v in (names, presence, relevance, attributions)}) != 1
    ):
        raise ValueError(
            "Expected one name, presence, relevance and attribution per concept"
        )
    threshold = observation_threshold(relevance)

    def reader(i):
        view = observer(*evidence(i))
        return dict(
            read_observation(names[i], presence[i], view["observation"]),
            relevance_view=view,
        )

    trace = explain(
        rule,
        relevance,
        attributions,
        reader,
        threshold=threshold,
        subject_word=None,
    )
    trace.update(
        pending=any(
            r["relevance_view"]["observation"] is None for r in trace["readers"]
        ),
        threshold=threshold,
        reporter=report(rule, original, attributions, trace["selected"]),
    )
    return trace
