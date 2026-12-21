"""Record named summaries for the image walkthroughs, keeping the original trials."""

import argparse
from functools import lru_cache
import json
from build_explorer import WEB, add_image_examples, attach_names, sample_data, unpack
from cxai.agents.verbalization import coverage_traces, evidence
from cxai_demos.datasets import vehicles
from cxai_demos.index import VARIANTS
from cxai_demos.language_agent import LocalAgent


def record(model):
    triangles = json.loads((WEB / "triangles.json").read_text())
    triangles["representatives"] = json.loads(
        (WEB / "representatives.json").read_text()
    )
    agent = LocalAgent(model)
    call = lru_cache(None)(agent)
    runs = {}
    try:
        for method, keys in dict(
            craft=["t123", "t102", "t101", "t70"],
            ice=["t70", "t185", "t123"],
            mcd=["t70", "t102", "t101", "t185"],
            ace=["t70"],
        ).items():
            runs[method] = {}
            samples = {
                k: unpack(triangles["cases"][method]["samples"][k]) for k in keys
            }
            if method in ("ice", "mcd"):
                case = next(c for c in VARIANTS if c.id == method)
                samples.update(
                    {k: sample_data(case, x) for k, x in vehicles.dataset().items()}
                )
                add_image_examples(method, samples)
                samples = {k: v for k, v in samples.items() if not k.startswith("k")}
            for sample in samples.values():
                for target, (_, row) in sample["targets"].items():
                    row["language"] = dict(
                        source=evidence(
                            row,
                            sample["concepts"],
                            target,
                            additive_bias=row.get("bias"),
                        )
                    )
            attach_names(samples, {"samples": {}}, method, triangles)
            for key, sample in samples.items():
                route = "provided" if key.startswith("x") else "presence"
                for target, (_, row) in sample["targets"].items():
                    language = row["language"]
                    source = (language if route == "provided" else language[route])[
                        "source"
                    ]
                    traces = coverage_traces(source, call)
                    runs[method][f"{key}/{target}/{route}"] = dict(
                        source=source, traces=traces
                    )
                    print(method, key, target, traces[-1]["summary"], flush=True)
    finally:
        agent.model.close()
    (WEB / "recordings-highlights.json").write_text(
        json.dumps(runs, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    record(parser.parse_args().model)
