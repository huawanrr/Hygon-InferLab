set -eu
m=/dev/shm/models/qwen4-35b-a3b
python - <<'PY'
from pathlib import Path
import json,shutil
s=Path('../SothisAI/model/Aihub/Qwen4-35B-A3B/main/Qwen4-35B-A3B')
d=Path('/dev/shm/models/qwen4-35b-a3b')
files=list(s.glob('*.safetensors'))
assert len(files)==33 and all(f.stat().st_size==(d/f.name).stat().st_size for f in files)
x=json.loads((s/'config.json').read_text())
shutil.copyfile(s/'config.json',d/'config.orig.json')
x.update(architectures=['Qwen4ExpForConditionalGeneration'],model_type='qwen4_exp',language_model_only=True)
x['text_config']['model_type']='qwen4_exp_text'
x['vision_config']['model_type']='qwen4_exp'
(d/'config.json').write_text(json.dumps(x))
print('33 shards verified')
PY
if [ -f "$1/run_moe" ]; then
 HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 timeout 100 python scripts/bench/moe_reduce.py >"$1/moe.json" 2>"$1/moe.log" || echo "MoE benchmark failed"
fi
unset VLLM_KV_CACHE_LAYOUT BW_IPC_DIR
if [ -n "${BW_PAGE:-}" ] || [ "${BW_SP:-0}" = 1 ] || [ "${BW_FIRST:-0}" = 1 ] || [ -n "${BW_TOPK:-}" ] || [ -n "${BW_KEEP:-}" ]; then
 export PYTHONPATH="$PWD/vllm_patches:$PWD:${PYTHONPATH:-}"
fi
if [ -f "$1/use_ipc" ]; then
 export BW_IPC_DIR=$(mktemp -d /dev/shm/bwipc.XXXXXXXX)
fi
for p in ${BW_PORTS:-8100 8101}; do
 if [ "$p" = 8101 ] && [ -f "$1/fixed_draft" ]; then
  export BW_FIXED_DRAFT=1 PYTHONPATH="$PWD/vllm_patches:${PYTHONPATH:-}"
 fi
 cards=0,1,2,3
 if [ "$p" = 8101 ]; then cards=4,5,6,7; fi
 export HIP_VISIBLE_DEVICES=$cards
 unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
 extra=()
 if [ -f "$1/$p.json" ]; then
  export PYTHONPATH="$PWD:/tmp/bwmoon:${PYTHONPATH:-}"
  export VLLM_MOONCAKE_BOOTSTRAP_PORT=$((8998+p-8100))
  export OMP_NUM_THREADS=1
  extra=(--kv-transfer-config "$(cat "$1/$p.json")")
 fi
 if [ -f "$1/$p.args" ]; then mapfile -t extra < "$1/$p.args"; fi
 if [ -n "${BW_UNIT:-}" ]; then
  extra+=(--prefix-match-unit "$BW_UNIT")
 fi
 if [ -f "$1/$p.extra" ]; then
  mapfile -t additions < "$1/$p.extra"
  extra+=("${additions[@]}")
 fi
 if [ "$p" = 8100 ] && [ -f "$1/retain_ple" ]; then
  extra+=(--prefix-cache-retention-interval "${BW_RETAIN:-${BW_PAGE:-528}}")
 fi
 defaults=()
 case " ${extra[*]} " in
  *" --compilation-config "*) ;;
  *) defaults+=(--compilation-config '{"cudagraph_mode":"full_decode_only"}');;
 esac
 case " ${extra[*]} " in
  *" --max-num-batched-tokens "*) ;;
  *) defaults+=(--max-num-batched-tokens 16384);;
 esac
 if [ "${BW_PROF:-0}" = 1 ];then
  defaults+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PWD/$1/profile$p\",\"torch_profiler_with_stack\":false,\"ignore_frontend\":true,\"torch_profiler_use_gzip\":true,\"max_iterations\":4}")
 fi
 setsid python -m vllm.entrypoints.openai.api_server --model "$m" --tokenizer "$m/tokenizer-compat" --served-model-name Qwen4-35B-A3B --host 127.0.0.1 --port "$p" --tensor-parallel-size 4 --dtype bfloat16 --kv-cache-dtype auto --enable-prefix-caching --gpu-memory-utilization 0.88 --max-model-len 65536 --max-num-seqs 64 "${defaults[@]}" "${extra[@]}" >"$1/$p.log" 2>&1 </dev/null &
 echo $! >"$1/$p.pid"
done
