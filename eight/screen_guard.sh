set -euo pipefail
name=$1
parent=$2
root=results/r4/$name
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
while kill -0 "$parent" 2>/dev/null; do
 if test -f "$root/guard.done";then break;fi
 sleep 2
done
test -f "$root/guard.done"
date
python -Bu eight/recheck.py "$root/stream.json" both first >"$root/stream.log" 2>&1 || echo check-stream
for path in first overlap;do
 bash eight/variant.sh "$name" "$path" 0 16 32
done
touch "$root/screen.done"
date
