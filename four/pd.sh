set -euo pipefail
ulimit -c 0
export BW_MATCHED_TP=2 OMP_NUM_THREADS=1 BW_PLE_TRACE=1 BW_ASYNC=1 BW_VARIANT=both
export BW_IPC_DIR=$(mktemp -d /dev/shm/bwipc.XXXXXXXX)
export BW_FEEDBACK=$(mktemp -d /dev/shm/bwfb.XXXXXXXX)
export PYTHONPATH="$PWD:/tmp/bwmoon:${PYTHONPATH:-}"
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
root=results/four
d=$root/${1:-pd}
mkdir "$d"
for lane in 0 1; do
 BW_LANE=$lane timeout 75 python four/packets.py >"$d/lane$lane.log" 2>&1
 echo "IPC lane $lane passed"
done
python scripts/deploy/configure.py "$d"
m=/dev/shm/models/qwen4-35b-a3b
block=${BW_BLOCK:-$(sed -nE 's/.*Setting attention block size to ([0-9]+) tokens.*/\1/p' "$root/dual/8100.log" | sort -u)}
[[ "$block" =~ ^[1-9][0-9]*$ ]]
echo "retention $block"
pids=()
finish(){
 for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null || true; done
 wait || true
 date
}
trap finish EXIT
for i in 0 1; do
 port=$((8100+i))
 args=()
 if test "$i" = 0; then args+=(--prefix-cache-retention-interval "$block"); fi
 HIP_VISIBLE_DEVICES=$((2*i)),$((2*i+1)) VLLM_MOONCAKE_BOOTSTRAP_PORT=$((8998+i)) python -m vllm.entrypoints.openai.api_server --model "$m" --tokenizer "$m/tokenizer-compat" --served-model-name Qwen4-35B-A3B --host 127.0.0.1 --port "$port" --tensor-parallel-size 2 --dtype bfloat16 --enable-prefix-caching --compilation-config '{"cudagraph_mode":"full_decode_only"}' --gpu-memory-utilization "${BW_MEM:-0.92}" --max-model-len 65536 --max-num-batched-tokens 4096 --max-num-seqs 32 --language-model-only --kv-transfer-config "$(cat "$d/$port.json")" "${args[@]}" >"$d/$port.log" 2>&1 &
 pids+=($!)
 echo $! >"$d/$port.pid"
done
for port in 8100 8101; do
 for j in {1..500}; do
  for p in "${pids[@]}"; do kill -0 "$p"; done
  if curl -sf "http://127.0.0.1:$port/health"; then break; fi
  sleep 3
 done
 curl -sf "http://127.0.0.1:$port/health"
 grep -q "BW_ALIGNMENT $block " "$d/$port.log"
done
python -u scripts/deploy/conductor.py pd >"$d/router.log" 2>&1 &
pids+=($!)
echo $! >"$d/router.pid"
url=http://127.0.0.1:8102
python -u scripts/bench/verify_server.py --wait-timeout 45 --base-url "$url" --out "$d/check.json"
python -u scripts/bench/compare_tokens.py "$d/parity.json" both
if [ "${BW_CAPACITY:-0}" = 1 ]; then
 bash scripts/bench/compare.sh "$d/burst" "$url" 0 16 32
 python scripts/bench/trace_parts.py "$d" "$d/burst"
 BW_VARIANT=resident bash scripts/bench/compare.sh "$d/bypass" "$url" 0 16 32
 python scripts/bench/trace_parts.py "$d" "$d/bypass"
 touch "$d/complete"
 exit 0
fi
if [ "${BW_RESIDENT:-0}" = 1 ]; then
 for mode in both resident; do
  BW_VARIANT=$mode bash scripts/bench/compare.sh "$d/$mode" "$url" 0 4
  python scripts/bench/trace_parts.py "$d" "$d/$mode"
 done
 for a in burst gap; do
  span=0
  if test "$a" = gap; then span=60; fi
  BW_VARIANT=resident bash scripts/bench/compare.sh "$d/$a" "$url" "$span" 16
  python scripts/bench/trace_parts.py "$d" "$d/$a"
 done
 touch "$d/complete"
 exit 0
fi
for mode in legacy both; do
 BW_VARIANT=$mode bash scripts/bench/compare.sh "$d/$mode" "$url" 0 4
 python scripts/bench/trace_parts.py "$d" "$d/$mode"
done
for s in burst gap; do
 span=0
 if test "$s" = gap; then span=60; fi
 for c in 16 32; do
  bash scripts/bench/compare.sh "$d/$s" "$url" "$span" "$c"
  python scripts/bench/trace_parts.py "$d" "$d/$s"
 done
done
touch "$d/complete"
