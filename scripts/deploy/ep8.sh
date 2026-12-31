set -eu
ulimit -c 0
dir=$1
mkdir "$dir"
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES VLLM_KV_CACHE_LAYOUT
m=/dev/shm/models/qwen4-35b-a3b
python -m vllm.entrypoints.openai.api_server --model "$m" --tokenizer "$m/tokenizer-compat" --served-model-name Qwen4-35B-A3B --host 127.0.0.1 --port 8102 --tensor-parallel-size 8 --enable-expert-parallel --dtype bfloat16 --kv-cache-dtype auto --enable-prefix-caching --compilation-config '{"cudagraph_mode":"full_decode_only"}' --gpu-memory-utilization 0.88 --max-model-len 65536 --max-num-batched-tokens 16384 --max-num-seqs 64 >"$dir/8102.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true' EXIT
echo "$pid" >"$dir/8102.pid"
until curl -sf http://127.0.0.1:8102/health; do kill -0 "$pid"; sleep 3; done
bash scripts/bench/sweep.sh "$dir" 16 32 64 128
PYTHONPATH=. python scripts/bench/long_replay.py --gap-scale 0.01 --out "$dir/long.jsonl"
echo completed
