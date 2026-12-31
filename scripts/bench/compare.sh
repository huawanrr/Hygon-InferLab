set -eu
root=$1
url=$2
span=$3
shift 3
mkdir -p "$root"
for c in "$@"; do
 test ! -e "$root/c$c.json"
 python -u scripts/bench/run_live_agent_bench.py --model Qwen4-35B-A3B --base-url "$url" --label "${root##*/}_$c" --salt "$(cat /proc/sys/kernel/random/uuid)" --num-sessions "$c" --concurrency "$c" --turns 8 --arrival-span "$span" --out "$root/c$c.json"
done
python scripts/bench/analyze.py "$root"
echo finished
