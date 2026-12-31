set -euo pipefail
ulimit -c 0
name=$1
parent=$2
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
d=results/r4/$name
while kill -0 "$parent" 2>/dev/null;do
 if test -e "$d/short.done";then break;fi
 sleep 4
done
test -e "$d/short.done"
date
BW_ORDER="restore evict resident" python -Bu eight/tier_test.py "$d" 8 6 tier8_rer
date
BW_ORDER="evict resident restore" python -Bu eight/tier_test.py "$d" 8 6 tier8_err
date
python eight/placement.py "$d" numa_repeat.json
bash eight/matrix.sh "$name" 16 cycle B5 B4 B3 B2 B1
python eight/placement.py "$d" numa_after.json
python eight/matrix_report.py
date
touch "$d/extra.done"
if [ "${LONG:-0}" = 1 ];then
 BASE=results/r4/dual/long8.jsonl BW_POLICY=active bash eight/long.sh "$name" both >"$d/long8.log" 2>&1
 python eight/long_parts.py "$d" long8
fi
date
