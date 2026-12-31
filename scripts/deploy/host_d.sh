set -eu
ulimit -c 0
dir=$1
mkdir "$dir"
export HIP_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=1 BW_HOST_PLE=1 PYTHONPATH="$PWD/vllm_patches:$PWD"
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES VLLM_KV_CACHE_LAYOUT
m=/dev/shm/models/qwen4-35b-a3b
timeout 180 python scripts/bench/uva.py >"$dir/uva.txt" 2>&1
python -m vllm.entrypoints.openai.api_server --model "$m" --tokenizer "$m/tokenizer-compat" --served-model-name Qwen4-35B-A3B --host 127.0.0.1 --port 8111 --tensor-parallel-size 1 --data-parallel-size 4 --enable-expert-parallel --enable-eplb --dtype bfloat16 --kv-cache-dtype auto --enable-prefix-caching --enforce-eager --gpu-memory-utilization 0.88 --max-model-len 65536 --max-num-batched-tokens 8192 --max-num-seqs 32 >"$dir/8111.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true' EXIT
echo $pid >"$dir/8111.pid"
until curl -sf http://127.0.0.1:8111/health; do kill -0 "$pid"; sleep 3; done
python -u scripts/bench/verify_server.py --base-url http://127.0.0.1:8111 --model Qwen4-35B-A3B --out "$dir/verify.json"
bash scripts/bench/compare.sh "$dir" http://127.0.0.1:8111 0 4
echo complete
