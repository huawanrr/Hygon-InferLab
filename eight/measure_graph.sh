set -euo pipefail
name=$1
waiter=$2
d=results/r4/$name
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
ulimit -c 0
while kill -0 "$waiter" 2>/dev/null;do
 if test -e "$d/cycle.done";then break;fi
 sleep 3
done
test -e "$d/cycle.done"
python -u eight/matrix_report.py
python -u eight/placement.py "$d" numa_cycle.json
date
test ! -f "$d/rank_drift.json"
python -u eight/rank_drift.py "$d/rank_drift.json" >"$d/rank_drift.log" 2>&1
date
python -u eight/decode_probe.py "$d/decoder_warm.json" 8101 4 4 16 32 4 16 32
date
for c in 16 32;do
 bash eight/variant.sh "$name" both 0 "$c"
 python eight/hetero_check.py "$d" "c$c"
done
for c in 16 32;do
 bash eight/variant.sh "$name" both 60 "$c"
done
date
touch "$d/short.done"
