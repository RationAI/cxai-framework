"""Reproduce the observation profiles from the exact prompts and rendered inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from meeting_agent import lookup, selections
from meeting_observer import LocalCalls, observed_run
from meeting_realizations import missing


class Unrecorded(Exception):
    """This exact observation or reading has no saved reply."""


class Responses:
    """Key each raw reply by its full input, never by a dataset or example ID."""

    def __init__(self, replies, calls=None, *, preview=False):
        self.replies = replies
        self.calls = calls
        self.preview = preview
        self.used = {}

    def fetch(self, kind, key, prompt, evidence):
        digest = kind + "/" + sha256(key.encode()).hexdigest()
        if digest in self.replies:
            reply = self.replies[digest]
        elif self.calls is not None:
            method = self.calls.vision if kind == "visual" else self.calls.language
            reply = method(prompt, evidence)
            self.replies[digest] = reply
        elif self.preview and kind == "visual":
            return None  # Display the exact input without inventing a reply.
        else:
            raise Unrecorded("No recording for this exact input")
        self.used[digest] = reply
        return reply

    def vision(self, prompt, image):
        return self.fetch("visual", prompt + image, prompt, image)

    def language(self, prompt, inputs):
        return self.fetch("text", "\n".join((prompt, *inputs)), prompt, inputs)


def readings(data, replies, *, birds, agent="observer"):
    results = {}
    for choice in selections(data):
        if (choice[0] == "birds") != birds:
            continue
        row = lookup(data, choice)
        if missing(choice, row, agent, extended=True):
            continue
        try:
            result = observed_run(
                data,
                choice,
                replies.vision,
                replies.language,
                realization="extended",
                agent=agent,
            )
        except Unrecorded:
            continue
        results["/".join(choice)] = result
    return results


def replay(data, archive, *, birds=False, agent="observer"):
    replies = json.loads(archive.read_text())["replies"] if archive.exists() else {}
    return readings(
        data, Responses(replies, preview=agent == "located"), birds=birds, agent=agent
    )


def record(data, model, projector, archive, cache, *, birds):
    from cxai_demos.language_agent import VisualNamer

    calls = LocalCalls(VisualNamer(model, projector).model, cache)
    replies = Responses({}, calls)
    try:
        results = readings(data, replies, birds=birds)
        blind = readings(data, replies, birds=birds, agent="blind")
        located = readings(data, replies, birds=birds, agent="located")
        context = readings(data, replies, birds=birds, agent="context")
    finally:
        calls.close()
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text(
        json.dumps(
            dict(model=model.name, projector=projector.name, replies=replies.used),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print(
        f"Recorded {len(located)} joint observations, {len(results)} two-map, {len(blind)} blind and {len(context)} contextual readings in {archive}"
    )


if __name__ == "__main__":
    from meeting import HERE, ROOT
    from serve_explorer import demo_examples

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("projector", type=Path)
    parser.add_argument(
        "--birds", action="store_true", help="Only record locally installed photographs"
    )
    args = parser.parse_args()
    data = demo_examples(local=args.birds)
    if args.birds and "birds" not in data:
        parser.error("Build the bird examples first")
    local = ROOT / "docs/local"
    archive = (local if args.birds else HERE) / "observations.json"
    cache = local / "cache" / args.model.name / args.projector.name
    record(data, args.model, args.projector, archive, cache, birds=args.birds)
    if args.birds:
        from meeting_birds import save_birds

        save_birds(data, archive)
