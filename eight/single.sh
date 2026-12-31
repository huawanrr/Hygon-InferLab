set -euo pipefail
ulimit -c 0
name=$1
kind=$2
d=results/r4/$name
m=/dev/shm/models/qwen4-35b-a3b
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES VLLM_KV_CACHE_LAYOUT
for p in 8100 8101 8102 8111; do
 if curl -sf --max-time 3 "http://127.0.0.1:$p/health"; then exit 20;fi
done
mkdir "$d"
python eight/runmeta.py "$d"
if [ -n "${BW_TOPK:-}" ];then export PYTHONPATH="$PWD/vllm_patches:$PYTHONPATH";fi
echo $$ >"$d/job.pid"
test -s "$m/config.orig.json"
case "$kind" in
 ep8)
  export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  port=8100
  opts=(--tensor-parallel-size 8 --enable-expert-parallel --compilation-config '{"cudagraph_mode":"full_decode_only"}' --max-num-batched-tokens 16384 --max-num-seqs 64)
  ;;
 peer|host)
  export HIP_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH="$PWD/vllm_patches:$PYTHONPATH"
  if [ "$kind" = peer ]; then
    test -e "$PEER_CHECK/done"
    export BW_PEER_PLE=1
  else
    export BW_HOST_PLE=1
  fi
  port=8111
  opts=(--tensor-parallel-size 1 --data-parallel-size 4 --enable-expert-parallel --enable-eplb --enforce-eager --max-num-batched-tokens 8192 --max-num-seqs 32)
  ;;
 *) exit 2;;
esac
if test -f "eight/$name.$port";then
 cp "eight/$name.$port" "$d/$port.extra"
 mapfile -t more < "$d/$port.extra"
 opts+=("${more[@]}")
fi
hy-smi >"$d/before"
date
setsid python -m vllm.entrypoints.openai.api_server --model "$m" --tokenizer "$m/tokenizer-compat" --served-model-name Qwen4-35B-A3B --host 127.0.0.1 --port "$port" --dtype bfloat16 --kv-cache-dtype auto --enable-prefix-caching --gpu-memory-utilization 0.88 --max-model-len 65536 "${opts[@]}" >"$d/$port.log" 2>&1 </dev/null &
echo $! >"$d/$port.pid"
url=http://127.0.0.1:$port
for i in {1..450};do
 kill -0 "$(cat "$d/$port.pid")"
 if curl -sf --max-time 4 "$url/health";then break;fi
 sleep 3
done
curl -sf --max-time 5 "$url/health"
if [ "$kind" = peer ];then test "$(grep -c BW_PLE_PEERS_OK "$d/$port.log")" -eq 4;fi
if [ "$kind" = host ];then test "$(grep -c BW_PLE_READY "$d/$port.log")" -eq 4;fi
python -u scripts/bench/verify_server.py --base-url "$url" --out "$d/verify.json" >"$d/verify.log" 2>&1
date
hy-smi >"$d/loaded"
touch "$d/ready"
qa=()
if [ "$kind" = ep8 ];then qa+=(--performance-only);fi
python -u four/isolated.py "$d" "$url" "${qa[@]}" > "$d/quality.log" 2>&1
if [ "$kind" = ep8 ];then
 if [ "${SINGLE_CHECK_ONLY:-0}" = 1 ];then exit 0;fi
 bash four/compare.sh "$d/burst" "$url" 0 16 32
 bash four/compare.sh "$d/gap" "$url" 60 16 32
 for a in "$d"/{burst,gap}/c{16,32}.json; do python eight/audit.py "$a";done
 touch "$d/short.done"
 BASE=results/r4/dual/long8.jsonl bash eight/long.sh "$name" ep8 > "$d/long8.log" 2>&1
else
 bash four/compare.sh "$d/burst" "$url" 0 4
 touch "$d/smoke.done"
fi
date
