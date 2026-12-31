set -eu
for n in {1..180}; do
 if grep -q '^finished' results/pd/sweep.log; then break; fi
 sleep 5
done
grep -q '^finished' results/pd/sweep.log
python scripts/bench/verify_server.py --base-url http://127.0.0.1:8103 --out results/ppd/verify.json
for c in 16 32; do
 python scripts/bench/run_live_agent_bench.py --base-url http://127.0.0.1:8103 --model Qwen4-35B-A3B --concurrency "$c" --num-sessions "$c" --turns 8 --label ppd_$c --salt "$(cat /proc/sys/kernel/random/uuid)" --out results/ppd/c$c.json
 curl -fsS 127.0.0.1:8103/state >results/ppd/state$c.json
done
echo finished
