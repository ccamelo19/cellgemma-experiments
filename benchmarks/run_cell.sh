#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=4
if [ "$#" -eq 0 ]; then
    exec python -Bu cell_app.py
fi
exec python -Bu predict_cell.py "$@"
