"""Repeat the naming calls on unchanged panels with an open naming question."""

import json
from argparse import ArgumentParser
from functools import lru_cache

from build_explorer import WEB
from cxai_demos.language_agent import VisualNamer


def compare(model, projector):
    data = json.loads((WEB / "kandinsky.json").read_text())
    vision = VisualNamer(model, projector)
    vision.prompt = (
        "Name the specific part or object shown in full color in each crop. "
        "Ignore the faint gray context. Give one short noun phrase shared by the crops, "
        "including color when useful."
    )
    print("Prompt", vision.prompt, flush=True)

    @lru_cache(maxsize=None)
    def ask(panel):
        return vision([panel]) if panel else None

    names = data["names"]
    try:
        for route, group in [
            ("Presence", names["presence"]),
            *names["attribution"].items(),
        ]:
            for i, block in enumerate(group, 1):
                print(
                    route,
                    i,
                    repr(block["label"]),
                    repr(ask(block["panel"])),
                    flush=True,
                )
    finally:
        vision.model.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("projector")
    args = parser.parse_args()
    compare(args.model, args.projector)
