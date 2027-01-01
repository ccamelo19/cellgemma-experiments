#!/bin/sh
# Run at repo root with a system-Python venv. Only named inputs are mounted.
set -eu
case $# in
  4|6|7) ;;
  *) echo "usage: $0 STUDY INITIAL SHEET NEW_OUTPUT_DIR [CENTROID LR [CONTACT]]" >&2; exit 2 ;;
esac
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
study=$1
count=$#
out=$4
mkdir -m 700 -- "$out"
set -- --clearenv --die-with-parent --ro-bind /usr /usr --dev /dev \
  --symlink usr/lib /lib --symlink usr/lib /lib64 --tmpfs /tmp \
  --setenv PYTHONPATH /deps --setenv OPENBLAS_NUM_THREADS 1 \
  --ro-bind "$2" /initial --ro-bind "$3" /sheet --bind "$out" /out \
  ${5:+--ro-bind "$5" /centroid} ${6:+--ro-bind "$6" /lr} ${7:+--ro-bind "$7" /contact}
for dep in numpy numpy.libs scipy scipy.libs; do
  if [ -d "$site/$dep" ]; then set -- "$@" --ro-bind "$site/$dep" "/deps/$dep"; fi
done
for file in benchmarks/GSE264477.samples.tsv benchmarks/frozen_replay.py benchmarks/diagnostics.py benchmarks/run_cytosig_replay.py \
            benchmarks/import_pdac_macrophage.py simulator/pairwise_cytosig.py; do
  set -- "$@" --ro-bind "$file" "/code/$file"
done
set -- "$@" /usr/bin/python -B /code/benchmarks/frozen_replay.py --study "$study" \
  --initial /initial --sheet /sheet --bundle /out/forecast.npz
if [ "$count" -ge 6 ]; then set -- "$@" --centroid /centroid --lr /lr; fi
if [ "$count" -eq 7 ]; then set -- "$@" --contact /contact; fi
bwrap "$@" > "$out/forecast.sha256"
cat "$out/forecast.sha256"
