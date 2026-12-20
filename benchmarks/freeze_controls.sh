#!/bin/sh
set -eu
# Run from repository root. Output goes through stdout, outside the sandbox.
design=$(mktemp)
trap 'rm -f "$design"' EXIT
/usr/bin/python -IB benchmarks/redact_design.py "$2" > "$design"
bwrap --clearenv --die-with-parent --ro-bind /usr /usr \
  --symlink usr/lib /lib --symlink usr/lib /lib64 --dev /dev \
  --ro-bind benchmarks/replay.py /code/replay.py \
  --ro-bind benchmarks/controls.py /code/controls.py \
  --ro-bind benchmarks/synthetic.py /code/synthetic.py \
  --ro-bind "$1" /initial --ro-bind "$design" /design \
  /usr/bin/python -B /code/controls.py /initial /design "$3"
