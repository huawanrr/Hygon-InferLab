set -euo pipefail
ulimit -c 0
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
m=/dev/shm/models/qwen4-35b-a3b
root=results/four
d=$root/$1
mkdir -p "$d"
test ! -e "$d/8100.pid"
for i in {1..600}; do
 grep -q '33 shards and tokenizer present' "$root/stage.log" && break
 if grep -q Traceback "$root/stage.log"; then exit 1; fi
 sleep 2
done
python scripts/deploy/stage.py
tp=4
batch=16384
seq=64
mem=${BW_MEM:-0.92}
cards=(0,1,2,3)
extra=()
case "$1" in
 dual*) tp=2; batch=4096; seq=32; cards=(0,1 2,3); extra+=(--language-model-only);;
 tp4*) ;;
 *) exit 2;;
esac
shift
pids=()
urls=()
finish(){
 for p in "${pids[@]}"; do
  if kill -0 "$p" 2>/dev/null; then kill -TERM "$p" || true; fi
 done
 wait || true
 date
}
trap finish EXIT
for i in "${!cards[@]}"; do
 port=$((8100+i))
 url=http://127.0.0.1:$port
 if curl -s "$url/health" >/dev/null; then exit 3; fi
 urls+=("$url")
 HIP_VISIBLE_DEVICES=${cards[$i]} python -m vllm.entrypoints.openai.api_server --model "$m" --tokenizer "$m/tokenizer-compat" --served-model-name Qwen4-35B-A3B --host 127.0.0.1 --port "$port" --tensor-parallel-size "$tp" --dtype bfloat16 --enable-prefix-caching --compilation-config '{"cudagraph_mode":"full_decode_only"}' --gpu-memory-utilization "$mem" --max-model-len 65536 --max-num-batched-tokens "$batch" --max-num-seqs "$seq" "${extra[@]}" "$@" >"$d/$port.log" 2>&1 &
 pids+=($!)
 echo $! >"$d/$port.pid"
done
for i in "${!urls[@]}"; do
 for j in {1..400}; do
  kill -0 "${pids[$i]}"
  if curl -sf "${urls[$i]}/health"; then break; fi
  sleep 3
 done
 curl -sf "${urls[$i]}/health"
done
url=$(IFS=,; echo "${urls[*]}")
date
python -u four/verify_server.py --base-url "${urls[0]}" --model Qwen4-35B-A3B --out "$d/check.json"
python -u four/golden.py "$d" "$url" | tee "$d/quality.log"
python -u four/isolated.py "$d" "$url" | tee "$d/isolated.log"
bash four/compare.sh "$d/burst" "$url" 0 16 32
if [ "${BW_BURST_ONLY:-0}" != 1 ]; then bash four/compare.sh "$d/gap" "$url" 60 16 32; fi
touch "$d/short.done"
if [ "${BW_FIXED:-0}" = 1 ]; then python -u four/fixed.py "$d" "$url" | tee "$d/fixed.log"; fi
touch "$d/complete"
