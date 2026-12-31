set -eu
ulimit -c 0
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
root=results/r4
while kill -0 "$1" 2>/dev/null;do sleep 4;done
date
test -e "$root/retain/screen.done"
test ! -e "$root/guard"
test ! -e "$root/canonical2.log"
python eight/stop.py retain
date
BW_CHECK=canonical HIP_VISIBLE_DEVICES=0 timeout -k 15 200 python -u eight/topk_check.py "$root/canonical2.json" > "$root/canonical2.log" 2>&1
python - "$root/canonical2.json" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))
assert len(rows)==12 and not any(row["methods"]["canonical"][key] for row in rows for key in ("unstable","mismatch","swapped"))
PY
date
BW_TOPK=canonical bash eight/guard.sh guard 1 >"$root/guard.log" 2>&1
date
