#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
if ! .venv/bin/python -c 'import flask, mido, numpy, scipy, soundfile, torch, yaml' >/dev/null 2>&1; then
    .venv/bin/python -m pip install -r requirements.txt
fi
export OPENBLAS_NUM_THREADS=1
exec .venv/bin/python -m studio.server "$@"
