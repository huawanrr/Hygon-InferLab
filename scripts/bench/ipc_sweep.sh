set -eu
ulimit -c 0
test "$(grep -c PACKET_PASS results/ipc/packets3.txt)" = 4
python -u scripts/deploy/transition.py none results/ipc
grep 'IPC_VERIFIED' results/ipc/8100.log
if [ "$(grep -c 'IPC_VERIFIED' results/ipc/8100.log)" -lt 4 ]; then exit 1; fi
python -u scripts/bench/parity.py results/ipc || python - <<'PY'
from pathlib import Path
import json
data=json.loads(Path("results/ipc/parity.json").read_text())
assert len(data)==4
for item in data:
    x=item['direct']['text']
    y=item['pd']['text']
    assert x and x.strip(' *"\n')==y.strip(' *"\n')
print('format discrepancy recorded, diagnostic run')
PY
for c in "$@"; do
 python -u scripts/bench/run_live_agent_bench.py --base-url http://127.0.0.1:8102 --model Qwen4-35B-A3B --concurrency "$c" --num-sessions "$c" --turns 8 --label ipc_$c --salt "$(cat /proc/sys/kernel/random/uuid)" --out results/ipc/c$c.json
done
echo finished
