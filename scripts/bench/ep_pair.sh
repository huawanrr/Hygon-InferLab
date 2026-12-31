set -eu
mkdir -p results/ep results/mtp
run() {
 local dir=results/$1
 local url=http://127.0.0.1:$2
 python -u scripts/bench/verify_server.py --wait-timeout 1500 --base-url "$url" --out "$dir/verify.json" >"$dir/verify.log" 2>&1 || return 1
 for c in 1 8 16; do
  curl -fsS "$url/metrics" >"$dir/before$c.txt"
  python -u scripts/bench/run_live_agent_bench.py --base-url "$url" --model Qwen4-35B-A3B --label "$1_$c" --num-sessions "$c" --concurrency "$c" --salt "$(cat /proc/sys/kernel/random/uuid)" --turns 8 --out "$dir/c$c.json" || return 1
  curl -fsS "$url/metrics" >"$dir/after$c.txt"
 done
}
run ep 8100 >results/ep/sweep.log 2>&1 &
a=$!
run mtp 8101 >results/mtp/sweep.log 2>&1 &
b=$!
wait "$a"
wait "$b"
echo finished
