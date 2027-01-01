#!/bin/sh
# Run at repository root. Only day-zero files and fixed priors are mounted.
set -eu
inputs=$1
centroid=$2
lr=$3
out=$4
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
mkdir -m 700 -- "$out"
set -- --clearenv --die-with-parent --ro-bind /usr /usr --dev /dev \
  --symlink usr/lib /lib --symlink usr/lib /lib64 --tmpfs /tmp \
  --setenv PYTHONPATH /deps --setenv OPENBLAS_NUM_THREADS 1 \
  --ro-bind "$inputs/initial.tsv" /inputs/initial.tsv --ro-bind "$inputs/inputs.json" /inputs/inputs.json \
  --ro-bind "$centroid" /centroid --ro-bind "$lr" /lr --bind "$out" /out
for dep in numpy numpy.libs scipy scipy.libs; do
  if [ -d "$site/$dep" ]; then set -- "$@" --ro-bind "$site/$dep" "/deps/$dep"; fi
done
for file in benchmarks/freeze_aml.py benchmarks/import_aml.py benchmarks/frozen_replay.py \
            benchmarks/diagnostics.py benchmarks/run_cytosig_replay.py \
            benchmarks/import_pdac_macrophage.py simulator/pairwise_cytosig.py; do
  set -- "$@" --ro-bind "$file" "/code/$file"
done
bwrap "$@" /usr/bin/python -B /code/benchmarks/freeze_aml.py /inputs /centroid /lr /out/forecast.npz > "$out/forecast.sha256"
cat "$out/forecast.sha256"
