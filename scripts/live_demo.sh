#!/usr/bin/env bash
# Run from a checkout with the optional inference libraries and weights installed.
set -eu
cd "$(dirname "$0")/.."
root=${CXAI_PRETRAINED:-build/pretrained}
export PYTHONPATH="$PWD/build/live-deps:$PWD/scripts:$PWD/src:$PWD/examples${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
model="$root/Qwen3VL-2B-Instruct-Q4_K_M.gguf"
projector="$root/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"
if [[ -f "$model" && -f "$projector" ]]; then
    set -- --vision "$model" "$projector" "$@"
fi
exec .venv/bin/python scripts/serve_explorer.py --pretrained "$root" "$@"
