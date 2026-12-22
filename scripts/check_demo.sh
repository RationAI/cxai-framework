#!/usr/bin/env bash
# Run from a checkout with the test dependencies, Node, Playwright and Chromium.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/build/live-deps:$PWD/scripts:$PWD/src:$PWD/examples${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv/bin/python -m pytest -q tests/test_agent.py tests/test_located.py tests/test_context_observer.py tests/test_meeting.py tests/test_end_user.py -k 'not test_meeting_offline_replays'
node tests/meeting_prose.cjs
node tests/observer_browser.cjs
node tests/presentation_browser.cjs
if [[ -d build/gallery-export || -n ${GALLERY_URL:-} ]]; then
    node tests/tour_browser.cjs
else
    echo "Tour browser checks require build/gallery-export or GALLERY_URL."
fi
if [[ ${1:-} == --live ]]; then
    .venv/bin/python tests/observer_live.py
fi
