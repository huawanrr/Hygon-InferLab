set -euo pipefail
name=$1
d=results/r4/$name
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts/bench"
bash eight/serve.sh "$name" pd
url=http://127.0.0.1:8102
date
python -u scripts/bench/compare_tokens.py "$d/isolated.json" both
if python -u scripts/bench/parity.py "$d" both >"$d/reused.log" 2>&1; then
 echo pass >"$d/verdict"
else
 test -s "$d/parity_both.json" || exit 3
 python -c 'import json,sys; assert len(json.load(open(sys.argv[1])))==4' "$d/parity_both.json"
 echo fail >"$d/verdict"
fi
touch "$d/quality.done"
if [ "${SMOKE_ONLY:-0}" = 1 ]; then exit 0;fi
for set in burst gap;do
 span=0
 if [ "$set" = gap ];then span=60;fi
 for c in 16 32;do
  BW_VARIANT=both bash four/compare.sh "$d/$set" "$url" "$span" "$c"
  python scripts/bench/trace_parts.py "$d" "$d/$set"
  python eight/audit.py "$d/$set/c$c.json"
 done
done
date
touch "$d/short.done"
