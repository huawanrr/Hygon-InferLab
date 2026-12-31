set -euo pipefail
ulimit -c 0
case "${BW_EP_ACCUM:-}" in ""|bf16|fp32) ;; *) echo "invalid BW_EP_ACCUM" >&2;exit 64;; esac
name=$1
d=results/r4/$name
m=/dev/shm/models/qwen4-35b-a3b
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/vllm_patches:$PWD:$PWD/scripts/bench:/tmp/bwmoon"
if [ "${BW_MTP_JOIN:-0}" = 1 ];then
 test "${BW_HET_PROFILE:-}" = mtp && test "${BW_FIRST_GRAPH:-0}" = 0 && test -n "${BW_VERIFY_LIMIT:-}" || exit 65
fi
export BW_BRIDGE=$(mktemp -d /dev/shm/bwhet.XXXXXXXX)
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES VLLM_KV_CACHE_LAYOUT
for p in 8100 8101 8102 8111; do
 if curl -sf --max-time 3 "http://127.0.0.1:$p/health";then exit 20;fi
done
test -f "$PEER_CHECK/done"
mkdir "$d"
python eight/runmeta.py "$d"
echo $$ >"$d/job.pid"
echo "$BW_BRIDGE" > "$d/bridge"
module=vllm_patches.hetero
connector=HeteroConnector
if [ "${BW_BRIDGE_CACHE:-0}" = 1 ];then
 module=vllm_patches.hetero_plus
 connector=HeteroCacheConnector
 export BW_FEEDBACK=$(mktemp -d /dev/shm/bwhfb.XXXXXXXX)
 echo "$BW_FEEDBACK" >"$d/feedback"
fi
hy-smi >"$d/before"
date
tile=${BW_QSA_TILE:-}
check=${BW_QSA_CHECK:-0}
for p in 8101 8100;do
 if [ "$p" = 8100 ];then
  role=kv_producer
  if [ -n "${tile:-}" ];then export BW_QSA_TILE="$tile" BW_QSA_CHECK="$check";fi
  export HIP_VISIBLE_DEVICES=0,1,2,3 BW_PEER_PLE=0
  opts=(--tensor-parallel-size 4 --prefix-cache-retention-interval 528 --max-num-batched-tokens "${BW_HP_BATCH:-4224}" --max-num-seqs 64 --compilation-config '{"cudagraph_mode":"full_decode_only"}')
  if [ "${BW_QOS:-0}" = 1 ];then opts+=(--scheduling-policy priority);fi
 else
  role=kv_consumer
  unset BW_QSA_TILE BW_QSA_CHECK
  export HIP_VISIBLE_DEVICES=4,5,6,7 BW_PEER_PLE=1
  opts=(--tensor-parallel-size 1 --data-parallel-size 4 --enable-expert-parallel --max-num-batched-tokens "${BW_HD_BATCH:-8192}" --max-num-seqs 32)
  if [ "${BW_HET_PROFILE:-}" = mtp ];then opts+=(--prefix-cache-retention-interval 1056);fi
  if [ "${BW_EPLB:-1}" = 1 ];then
   opts+=(--enable-eplb)
   if [ "${BW_HET_PROFILE:-}" != mtp ];then opts+=(--no-async-scheduling);fi
   case "${BW_REDUNDANT:-0}" in 0|4) ;; *) exit 62;; esac
   ep_cfg=$(python -c 'import json,os;print(json.dumps(dict(log_balancedness=os.getenv("BW_EP_LOG")=="1",log_balancedness_interval=500,num_redundant_experts=int(os.getenv("BW_REDUNDANT","0")))))')
   opts+=(--eplb-config "$ep_cfg")
  fi
  if [ "${BW_PROF:-0}" = 1 ];then
   opts+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PWD/$d/profile$p\",\"torch_profiler_with_stack\":false,\"ignore_frontend\":true,\"torch_profiler_use_gzip\":true,\"max_iterations\":0}")
  fi
  if [ "${BW_D_GRAPH:-0}" = 1 ];then
   opts+=(--compilation-config '{"mode":0,"cudagraph_mode":"full_decode_only","cudagraph_capture_sizes":[1,2,4,8,16,32]}')
  else
   opts+=(--enforce-eager)
  fi
 fi
 if [ "${BW_HET_PROFILE:-}" = mtp ];then
  opts+=(--speculative-config '{"method":"mtp","num_speculative_tokens":1}' --no-async-scheduling)
 fi
 if [ -e "eight/$name.$p" ]; then
  cp "eight/$name.$p" "$d/$p.extra"
  mapfile -t add < "$d/$p.extra"
  opts+=("${add[@]}")
 fi
 echo '{"kv_connector":"'$connector'","kv_connector_module_path":"'$module'","kv_role":"'$role'"}' > "$d/$p.json"
 setsid python -m vllm.entrypoints.openai.api_server --model "$m" --tokenizer "$m/tokenizer-compat" --served-model-name Qwen4-35B-A3B --host 127.0.0.1 --port "$p" --dtype bfloat16 --kv-cache-dtype auto --enable-prefix-caching --gpu-memory-utilization 0.88 --max-model-len 65536 --kv-transfer-config "$(cat "$d/$p.json")" "${opts[@]}" >"$d/$p.log" 2>&1 </dev/null &
 echo $! >"$d/$p.pid"
done
for p in 8101 8100;do
 for i in {1..450};do
  for j in 8101 8100;do kill -0 "$(cat "$d/$j.pid")";done
  if curl -sf --max-time 4 http://127.0.0.1:$p/health;then break;fi
  sleep 3
 done
 curl -sf --max-time 4 http://127.0.0.1:$p/health
done
test "$(grep -c 'BW_PLE_PEERS_OK' "$d/8101.log")" -eq 4
date
hy-smi > "$d/loaded"
if [ "${BW_FOCUSED:-0}" != 1 ];then
BW_VERIFY_SALT=$(cat /proc/sys/kernel/random/uuid) python -u scripts/bench/verify_server.py --base-url http://127.0.0.1:8101 --out "$d/d_verify.json" >"$d/d_verify.log" 2>&1
touch "$d/worker.done"
if [ "${BW_RANK_CHECK:-0}" = 1 ];then
 date
 python -u eight/rank_drift.py "$d/rank_early.json" >"$d/rank_early.log" 2>&1
 date
fi
if [ "${BW_LAYER_CHECK:-0}" = 1 ];then
 date
 test "$(grep -c 'BW_LAYER_AUDIT' "$d/8101.log")" -eq 4
 if ! python -u eight/layer_check.py "$d" layer_early >"$d/layer_early.log" 2>&1; then
  echo "incomplete layer diagnostic"
  tail -7 "$d/layer_early.log"
  curl -sf --max-time 10 http://127.0.0.1:8101/health
 fi
 date
fi
fi
export BW_VARIANT=both
setsid python -u scripts/deploy/conductor.py pd >"$d/router.log" 2>&1 </dev/null &
echo $! >"$d/router.pid"
url=http://127.0.0.1:8102
if [ "${BW_FOCUSED:-0}" = 1 ];then
 test "${BW_FIRST:-0}" = 1
 for i in {1..60};do if curl -sf --max-time 3 "$url/health";then break;fi; sleep 1;done
 curl -sf --max-time 3 "$url/health"
 touch "$d/ready" "$d/focused.done"
 exit 0
fi
BW_VERIFY_SALT=$(cat /proc/sys/kernel/random/uuid) python -u scripts/bench/verify_server.py --wait-timeout 40 --base-url "$url" --out "$d/verify.json" >"$d/verify.log" 2>&1
touch "$d/ready"
date
if [ "${BW_RUN_PROBE:-0}" = 1 ];then
 python -u eight/decode_probe.py "$d/decoder.json" 8101 4 4 4 16 16 >"$d/decoder.log" 2>&1
fi
BW_DIAG_DP=0 python -u scripts/bench/compare_tokens.py "$d/isolated.json" both
python -u scripts/bench/parity.py "$d" both >"$d/reused.log" 2>&1 || test -s "$d/parity_both.json"
bash eight/variant.sh "$name" both 0 4
python eight/hetero_check.py "$d"
touch "$d/smoke.done"
date
