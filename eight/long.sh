set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD:$PWD/scripts/bench" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
d=results/r4/$1
variant=$2
job=${3:-long8}
sessions=${SESSIONS:-8}
gap=${GAP:-1}
base=${BASE:--}
url=http://127.0.0.1:8102
args=()
case "$variant" in
 dual) url=http://127.0.0.1:8100,http://127.0.0.1:8101;;
 ep8) url=http://127.0.0.1:8100;;
 *) args+=(--variant "$variant");;
esac
if [ -n "${TRACE_STAGE:-}" ];then args+=(--stage "$TRACE_STAGE"); fi
if [ "${INTERLEAVE:-0}" = 1 ];then args+=(--interleave);fi
if [ "${LIVE:-0}" = 1 ]; then
 args+=(--capture-replies)
else
 args+=(--replay-replies "${REFERENCE:-eight/reference.jsonl}")
fi
test -f results/r4/dry.done
test ! -e "$d/$job.jsonl"
ports=(8100 8101)
profile=""
case "$variant" in
 ep8) ports=(8100);;
 dual) ;;
 *) if [ -e "$d/manifest.json" ] || [ "$variant" = first ];then
     profile=$(python -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["env"].get("BW_HET_PROFILE",""))' "$d/manifest.json")
    fi;;
esac
save_metrics() {
 local side=$1 port path
 for port in "${ports[@]}"; do
  path="$d/$job.$port.$side"
  curl -sf --max-time 4 http://127.0.0.1:$port/health
  test ! -e "$path"
  curl -sf --max-time 30 http://127.0.0.1:$port/metrics >"$path.partial"
  test -s "$path.partial"
  if [ "$port" = 8101 ] && [ "$profile" = mtp ];then
   python -B -c 'import sys;sys.path.insert(0,"eight");from sweep import counters;print("verification",counters(open(sys.argv[1]).read()))' "$path.partial"
  fi
  mv -n "$path.partial" "$path"
  test ! -e "$path.partial"
 done
}
if [ "$profile" = mtp ];then PYTHONPATH="$PYTHONPATH:$PWD/benchmarks/trace_replayer" python -B eight/preflight.py --authorize "$d" 282;fi
echo $$ >"$d/$job.pid"
date
for api in ${url//,/ }; do curl -sf --max-time 5 "$api/health"; done
save_metrics before
python -Bu eight/replay.py --sessions "$sessions" --url "$url" --gap-scale "$gap" --out "$d/$job.jsonl" "${args[@]}"
save_metrics after
python eight/audit.py "$d/$job.jsonl" "$base"
touch "$d/$job.done"
date
