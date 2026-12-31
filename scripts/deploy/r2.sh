set -eu
ulimit -c 0
export OMP_NUM_THREADS=1
base=results/r2
until grep -q finished "$base/dp_gap.log"; do
 if grep -qE 'Traceback|Error:' "$base/dp_gap.log"; then exit 1; fi
 sleep 3
done
python - <<'PY'
import json
for d in ("dp","dp_gap"):
 for c in (16,32):
  x=json.load(open(f"results/r2/{d}/c{c}.json"))["summary"]
  assert x["succeeded"]==c*8 and not x["failed"]
PY
python -c 'from scripts.deploy.transition import stop; from pathlib import Path; stop(Path("results/r2/dp"))'
export BW_FEEDBACK=$(mktemp -d /dev/shm/bwfb.XXXXXXXX)
export BW_ASYNC=1 BW_PLE_TRACE=1 BW_VARIANT=legacy
for i in 1 2 3; do
 if ! PYTHONPATH=. timeout 75 python scripts/bench/ipc_packets.py >"$base/packets$i.txt" 2>&1; then
  export BW_ASYNC=0
  break
 fi
done
echo "BW_ASYNC=$BW_ASYNC"
python scripts/deploy/configure.py "$base/ipc"
touch "$base/ipc/use_ipc"
python scripts/deploy/transition.py none "$base/ipc"
for mode in legacy aligned; do
 python scripts/bench/compare_tokens.py "$base/$mode.json" "$mode"
done
url=http://127.0.0.1:8102
for mode in legacy aligned; do
 BW_VARIANT=$mode bash scripts/bench/compare.sh "$base/${mode}_probe" "$url" 0 4
done
if [ "$BW_ASYNC" = 1 ]; then
 BW_VARIANT=both bash scripts/bench/compare.sh "$base/both_probe" "$url" 0 4
fi
echo ready
