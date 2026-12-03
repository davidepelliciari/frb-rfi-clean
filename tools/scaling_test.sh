#!/bin/bash
# scaling_test.sh - strong-scaling test of the pipeline: the same file with 1, 2, 4, ... processes.
#
#   bash tools/scaling_test.sh INPUT.fil WORKDIR [NPROC ...]        (default NPROC: 1 2 4 8 16 32)
#
# For every N it runs rfi_pipeline.py --nproc N into WORKDIR/nN/, records the run time of each step
# (WORKDIR/scaling.csv) and checks that the output is identical to the one with the first N (the
# reference, normally 1). Only the reference output is kept; the others are deleted after the check.
# A first run with the largest N (not timed) fills the page cache, so that all timed runs see the same
# disk state. Run it on an otherwise idle machine.
set -euo pipefail
IN=$(readlink -f "$1"); W=$2; shift 2
NPS=${*:-1 2 4 8 16 32}
HERE=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W"
NAME=$(basename "$IN")
CSV=$W/scaling.csv
echo "nproc,step1_s,step2_s,step3_s,step4_s,total_s,identical" > "$CSV"
MAXN=$(echo $NPS | tr ' ' '\n' | sort -n | tail -1)
echo "warm-up (page cache), $MAXN processes ..."
python3 "$HERE/rfi_pipeline.py" "$IN" "$W/warmup/" --nproc "$MAXN" --force > "$W/warmup.log" 2>&1
rm -rf "$W/warmup"
REF=""
for N in $NPS; do
    echo "nproc $N ..."
    python3 "$HERE/rfi_pipeline.py" "$IN" "$W/n$N/" --nproc "$N" --force > "$W/n$N.log" 2>&1
    OUT=$W/n$N/$NAME
    if [ -z "$REF" ]; then REF=$OUT; SAME=reference
    elif cmp -s "$OUT" "$REF"; then SAME=yes; else SAME=NO; fi
    python3 - "$OUT.pipeline/pipeline.json" "$N" "$SAME" >> "$CSV" <<'EOF'
import json, sys
j = json.load(open(sys.argv[1])); s = j["steps"]
print(",".join([sys.argv[2]] + [str(s[k]["runtime_s"]) for k in ("1", "2", "3", "4")] + [str(j["runtime_s"]), sys.argv[3]]))
EOF
    tail -1 "$CSV"
    if [ "$OUT" != "$REF" ]; then rm -f "$OUT"; fi
done
echo "results: $CSV"
