set -euo pipefail
name=$1
d=results/r4/$name
n=$2
tag=$3
shift 3
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
ulimit -c 0
for stage in "$@"; do
 case "$stage" in
 B0) p=8100;;
 dual) p=8100;;
 *) p=8102;;
 esac
 curl -sf --max-time 5 http://127.0.0.1:$p/health
 label=${tag}_${stage}_c$n
 test ! -e "$d/$label"
 date
 python -u eight/cycle.py "$d" "$stage" "$n" "$label" >"$d/$label.log" 2>&1 || {
  tail -8 "$d/$label.log"
  exit 1
 }
 test -f "$d/$label/done"
 tail -1 "$d/$label.log"
done
date
touch "$d/${tag}_c$n.done"
