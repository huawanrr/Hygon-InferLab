set -euo pipefail
name=$1
waiter=$2
d=results/r4/$name
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
ulimit -c 0
while kill -0 "$waiter" 2>/dev/null;do
 if test -e "$d/smoke.done";then break;fi
 sleep 3
done
test -e "$d/smoke.done"
date
BW_DIAG_DP=0 python -Bu scripts/bench/compare_tokens.py "$d/quality_pinned.json" both
date
python -Bu eight/tier_test.py "$d" 1 1 tier1
date
python -Bu eight/tier_test.py "$d" 8 6 tier8
date
bash eight/matrix.sh "$name" 8 cycle B1 B2 B3 B4 B5
date
touch "$d/cycle.done"
