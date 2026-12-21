"""Re-run the actual vision model on the bundled observer inputs, without a cache."""

from pathlib import Path
import json
import os

from cxai_demos.language_agent import VisualNamer
from meeting_observer import LocalCalls
from meeting_recordings import Responses

ROOT = Path(__file__).resolve().parents[1]


def main():
    directory = Path(os.environ.get("CXAI_PRETRAINED", ROOT / "build/pretrained"))
    archive = json.loads((ROOT / "examples/web/meeting/observations.json").read_text())
    html = (ROOT / "docs/index.html").read_text()
    key = 'id="located-recordings" type="application/json">'
    traces = json.loads(html.split(key)[1].split("</script>")[0])
    calls = LocalCalls(
        VisualNamer(
            directory / archive["model"], directory / archive["projector"]
        ).model
    )
    fresh = Responses({}, calls)
    changed = []
    try:
        # Keep distinct concept images, reusing only byte-identical calls in this run.
        for path, trace in traces.items():
            if not path.startswith(("pairs/balanced/ice5/", "vehicles/parts/ice/", "vehicles/parts/crp/x3", "vehicles/parts/mcd/x3")):
                continue
            for reader in trace["readers"]:
                view = reader["relevanceView"]
                if "reply" not in view:
                    continue
                result = fresh.vision(view["prompt"], view["image"])
                print(path, reader["index"], result, flush=True)
                if result != view["reply"]:
                    changed.append((path, reader["index"], result, view["reply"]))
    finally:
        calls.close()
    assert fresh.used, "No live images were checked"
    if changed:
        raise AssertionError(
            f"Review changed observations against the tested recordings: {changed}"
        )
    print(f"{len(fresh.used)} distinct live vision calls match the checked replies.")


if __name__ == "__main__":
    main()
