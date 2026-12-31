set -euo pipefail
name=$1
variant=$2
span=$3
shift 3
d=results/r4/$name
export OMP_NUM_THREADS=1 BW_VARIANT=$variant PYTHONPATH="$PWD:$PWD/scripts/bench"
url=http://127.0.0.1:8102
curl -sf --max-time 5 "$url/health"
dest=$d/${LABEL:-$variant}
if [ "$span" != 0 ];then dest=${dest}_gap;fi
date
for c in "$@"; do
 if [ "$c" -gt 4 ];then PYTHONPATH="$PYTHONPATH:$PWD/benchmarks/trace_replayer" python -B eight/preflight.py --authorize "$d" "$c";fi
 bash four/compare.sh "$dest" "$url" "$span" "$c"
 python scripts/bench/trace_parts.py "$d" "$dest"
 python eight/audit.py "$dest/c$c.json"
done
date
touch "$dest/complete"
