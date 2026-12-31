set -eu
dir=$1
shift
base=http://127.0.0.1:
model=Qwen4-35B-A3B
verify() {
 python -u scripts/bench/verify_server.py --wait-timeout 1900 --base-url "$base$1" --model "$model" --out "$dir/verify$1.json" >"$dir/verify$1.log" 2>&1
}
if [ "${dir##*/}" = dp ]; then
 verify 8100 &
 a=$!
 verify 8101 &
 b=$!
 wait "$a"
 wait "$b"
 urls="${base}8100,${base}8101"
else
 verify 8102
 urls="${base}8102"
fi
for c in "$@"; do
 python -u scripts/bench/run_live_agent_bench.py --model "$model" --base-url "$urls" --label "${dir##*/}_$c" --salt "$(cat /proc/sys/kernel/random/uuid)" --num-sessions "$c" --concurrency "$c" --turns 8 --out "$dir/c$c.json"
done
echo finished
