"""Serve the packaged explorer and run a local agent on the selected inputs."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

from build_explorer import ROOT, unpack
from meeting_agent import selections
from cxai_demos.language_agent import LocalAgent, VisualNamer
from cxai_demos.spatial_agent import compose_spatial
from cxai_demos.word_choice import compare_words
from cxai_demos.visual_naming import photo_observations, shape_name, shape_consensus

from cxai.agents.exemplars import block_name
from cxai.agents.verbalization import (
    DEFAULT_COVERAGE,
    compose,
    evidence,
    select_concepts,
)


def visual_reading(sample, target, route, vision, chosen):
    blocks = sample["naming"][route]
    if route == "attribution":
        blocks = blocks[target]
    consensus = blocks and blocks[0].get("consensus")
    prompt = (
        blocks[0]["crop_prompt"]
        if consensus or route == "context"
        else sample["naming"]["prompt"]
    )

    def ask(panel):
        return vision([panel], prompt=prompt)

    labels, observations = [], []
    for i, block in enumerate(blocks):
        if i not in chosen:
            # Unselected blocks retain their saved labels for the comparison table.
            label, answers = block["label"], None
        elif not block["panel"]:
            label, answers = None, []
        elif "observations" in block:
            label, answers = photo_observations(block, ask)
            if consensus:
                label = shape_consensus(answers)
        else:
            label = ask(block["panel"]) if block["panel"] else None
            answers = [label] if label else []
            if "strip_answer" in block:
                label = shape_name(label)
        labels.append(label)
        observations.append(answers)
    names = [block_name(i, label) for i, label in enumerate(labels)]
    if consensus or route == "context":
        names = [name.replace("Block ", "Concept ", 1) for name in names]
    row = sample["targets"][target][1]
    source = evidence(row, names, target, additive_bias=row.get("bias"))
    return dict(labels=labels, observations=observations, source=source, prompt=prompt)


def presentation_trace(data, choice):
    """Select only stored questions and evidence for a valid example."""
    if (
        not isinstance(choice, list)
        or len(choice) != 5
        or not all(isinstance(s, str) for s in choice)
    ):
        raise ValueError
    dataset, model, method, key, mode = choice
    if dataset == "nsfr" and method in ("groups", "shapley"):
        entry = data[dataset][model]["samples"][key][method]
    elif dataset in ("sums", "pairs") and method in ("cbm", "ice"):
        entry = data[dataset]["models"][model]["samples"][key][method]
    elif (dataset, model) in (
        ("vehicles", "parts"),
        ("triangles", "count"),
    ) and method in ("ice", "mcd"):
        entry = data[dataset][key][method]
    else:
        raise ValueError
    trace = entry["trace"]
    if mode == "reader" and len(trace["readers"]) == 1:
        return trace["readers"], None
    if mode != "writer":
        raise ValueError
    return trace["readers"], trace["writer"]["question"]


def presentation_run(agent, readers, question):
    fresh = [
        dict(reader, raw=agent(reader["question"], tuple(reader["inputs"])))
        for reader in readers
    ]
    reports = [r["raw"] for r in fresh]
    summary = agent(question, tuple(reports)) if question else " ".join(reports)
    return dict(
        readers=fresh, writer=dict(inputs=reports, question=question, raw=summary)
    )


def replay_presentation(agent, readers, question):
    return presentation_run(agent, readers, question)["writer"]["raw"]


def talk_run(data, key, mode, agent, vision=None):
    if mode not in ("full", "first"):
        raise ValueError("Invalid selection")
    case = data["cases"][key]
    terms = case["terms"][:1] if mode == "first" else case["terms"]
    names = {}
    for term in terms:
        ref = data["refs"][term["key"]]
        names[term["key"]] = (
            vision([ref["image"]], prompt=ref["question"]) if vision else ref["raw"]
        )
    trace = compose_spatial(case, names, agent, limit=len(terms))
    return dict(names=names, trace=trace)


@lru_cache(maxsize=1)
def demo_examples(*, local=False):
    demo = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    payload = demo.split('<script id="data" type="application/json">', 1)[1]
    data = json.loads(payload.split("</script>", 1)[0])
    path = ROOT / "docs/local/birds.js"
    if local and path.exists():
        bundle = json.loads(
            path.read_text().removeprefix("window.localBirds=").rstrip(";\n")
        )
        data["birds"] = bundle["data"]
    return data


def handler(page, agent, vision=None, pretrained=None):
    if page is not None:
        stage = (ROOT / "build/legacy/presentation.html").read_text(encoding="utf-8")
        examples = json.loads(
            stage.split('<script type="application/json" id="examples">', 1)[1].split(
                "</script>", 1
            )[0]
        )
        payload = page.split('<script id="data" type="application/json">', 1)[1]
        cases = {
            item["id"]: item["samples"]
            for item in json.loads(payload.split("</script>", 1)[0])["cases"]
        }

    @lru_cache(maxsize=1)
    def samples(method):
        return unpack(cases[method])

    @lru_cache(maxsize=1)
    def observer():
        from meeting_observer import LocalCalls

        network = VisualNamer(*vision) if isinstance(vision, tuple) else vision
        return LocalCalls(network.model)

    inference = Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, content_type):
            body = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/cxai-ready" and pretrained is not None:
                # The local file can check availability. No cross-origin access to data.
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "null")
                self.send_header("Access-Control-Expose-Headers", "X-CXAI-Demo")
                self.send_header("X-CXAI-Demo", "live")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            if self.path == "/local/birds.js":
                path = ROOT / "docs/local/birds.js"
                return self.reply(
                    path.read_text() if path.exists() else "", "application/javascript"
                )
            route = self.path.partition("?")[0]
            if route in (
                "/",
                "/index.html",
                "/demo.html",
                "/meeting.html",
                "/demo-birds.html",
            ):
                selected = (ROOT / "docs/index.html").read_text(encoding="utf-8")
            elif page is not None and route == "/legacy/index.html":
                selected = page
            elif page is not None and route == "/legacy/presentation.html":
                selected = stage
            elif page is not None and route == "/legacy/talk.html":
                selected = (ROOT / "build/legacy/talk.html").read_text(encoding="utf-8")
            else:
                return self.send_error(404)
            tag = (
                '<body data-live="true" data-vision="true" data-observer="true">'
                if vision
                else '<body data-live="true">'
            )
            if pretrained is not None:
                config = json.dumps(pretrained.catalogue).replace("<", r"\u003c")
                selected = selected.replace(
                    "<body>",
                    "<body><script>window.liveModels=" + config + ";</script>",
                    1,
                )
            self.reply(selected.replace("<body>", tag, 1), "text/html")

        def do_POST(self):
            # Keep GET and readiness checks responsive during CPU inference.
            with inference:
                self.infer()

        def infer(self):
            if self.path == "/pretrained" and pretrained is not None:
                host = f"127.0.0.1:{self.server.server_port}"
                if (
                    self.headers.get("Host") != host
                    or self.headers.get("Origin") != "http://" + host
                    or self.headers.get_content_type() != "application/json"
                ):
                    return self.send_error(403)
                try:
                    length = int(self.headers["Content-Length"])
                    if not 0 < length < 8 * 1024 * 1024:
                        raise ValueError("File too large.")
                    args = json.loads(self.rfile.read(length))
                    models = (
                        tuple(Path(p).name for p in vision)
                        if isinstance(vision, tuple)
                        else None
                    )
                    result = pretrained.run(args, observer if vision else None, models)
                    self.reply(
                        json.dumps(result, allow_nan=False, separators=(",", ":")),
                        "application/json",
                    )
                except (KeyError, ValueError, TypeError, IndexError, OSError) as exc:
                    self.reply(
                        json.dumps({"error": str(exc)[:180]}), "application/json"
                    )
                return
            if page is None and self.path != "/meeting-agent":
                return self.send_error(404)
            # Reject cross-origin requests. No user-supplied prompts, paths or model URLs.
            host = f"127.0.0.1:{self.server.server_port}"
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
            ):
                return self.send_error(403)
            if (
                self.path
                not in ("/verbalize", "/present", "/talk-agent", "/meeting-agent")
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send_error(400)
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length < 1024:
                    raise ValueError
                args = json.loads(self.rfile.read(length))
                if self.path == "/meeting-agent":
                    from meeting_observer import observed_run

                    if (
                        not vision
                        or set(args) != {"choice", "realization", "agent"}
                        or args["agent"]
                        not in ("observer", "blind", "context", "located")
                        or args["realization"] != "extended"
                    ):
                        raise ValueError
                    data = demo_examples(local=True)
                    choice = tuple(args["choice"])
                    if choice not in selections(data):
                        raise ValueError

                    # In demo-only mode initialize the network on the first
                    # actual call. Invalid or incomplete requests need no model.
                    def visual(prompt, image):
                        return observer().vision(prompt, image)

                    def language(prompt, inputs):
                        return observer().language(prompt, inputs)

                    result = observed_run(
                        data,
                        choice,
                        visual,
                        language,
                        realization="extended",
                        agent=args["agent"],
                    )
                    self.reply(json.dumps(result), "application/json")
                    return
                if self.path == "/talk-agent":
                    data = json.loads(
                        (ROOT / "examples/web/talk/agents.json").read_text()
                    )
                    if args.get("fresh") and not vision:
                        raise ValueError
                    result = talk_run(
                        data,
                        args["case"],
                        args["mode"],
                        agent,
                        vision if args.get("fresh") else None,
                    )
                    self.reply(json.dumps(result), "application/json")
                    return
                if self.path == "/present":
                    readers, question = presentation_trace(examples, args["choice"])
                    try:
                        trace = presentation_run(agent, readers, question)
                    except Exception:
                        self.send_error(500, "Language model call failed")
                        raise
                    self.reply(
                        json.dumps(dict(response=trace["writer"]["raw"], trace=trace)),
                        "application/json",
                    )
                    return
                idx = args["version"]
                if idx not in (0, 1):
                    raise ValueError
                sample = samples(args["method"])[args["input"]]
                if args.get("direction"):
                    sample = sample["direction"]
                if idx == 1 and args["target"] == "compare":
                    blocks = sample["comparison"]["blocks"]
                    trace = compare_words(blocks, agent)
                    self.reply(json.dumps(dict(trace=trace)), "application/json")
                    return
                language = sample["targets"][args["target"]][idx]["language"]
                route = args.get("route", "provided")
                if route not in ("provided", "presence", "attribution", "context"):
                    raise ValueError
                source = (language if route == "provided" else language[route])[
                    "source"
                ]
                coverage = args.get("coverage", DEFAULT_COVERAGE)
                if type(coverage) not in (int, float) or not 0 < coverage <= 1:
                    raise ValueError
                fresh = args.get("vision", False)
                if fresh and (vision is None or route == "provided"):
                    raise ValueError
            except (KeyError, ValueError, IndexError, TypeError):
                return self.send_error(400)
            try:
                naming = None
                if fresh:
                    chosen = select_concepts(source, coverage)["concepts"]
                    naming = visual_reading(
                        sample, args["target"], route, vision, chosen
                    )
                    source = naming["source"]
                trace = compose(source, agent, coverage=coverage)
            except Exception:
                self.send_error(500, "Language model call failed")
                raise
            self.reply(
                json.dumps(dict(model=agent.name, trace=trace, naming=naming)),
                "application/json",
            )

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", nargs="?", help="Optional GGUF chat model for the legacy explorer"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--vision",
        nargs=2,
        metavar=("MODEL", "PROJECTOR"),
        help="Enable fresh visual naming with a local GGUF and its projector",
    )
    parser.add_argument(
        "--pretrained",
        metavar="DIRECTORY",
        help="Enable live inference from local pretrained_assets.py files",
    )
    args = parser.parse_args()
    pretrained = None
    if args.pretrained:
        from pretrained import Demo

        pretrained = Demo(args.pretrained)
    if args.model:
        legacy = ROOT / "build/legacy"
        if not all(
            (legacy / asset).exists()
            for asset in ("index.html", "presentation.html", "talk.html")
        ):
            parser.error(
                "Build the archived explorer and slides first with scripts/build_explorer.py and scripts/presentation.py"
            )
        page = (legacy / "index.html").read_text(encoding="utf-8")
        agent = LocalAgent(args.model)
        vision = VisualNamer(*args.vision) if args.vision else None
    else:
        page = agent = None
        vision = tuple(args.vision) if args.vision else None
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port), handler(page, agent, vision, pretrained)
    ) as server:
        print(f"Explorer ready at http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
