set -euo pipefail
ulimit -c 0
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES VLLM_TUNED_CONFIG_FOLDER
export VLLM_CACHE_ROOT=$(python eight/cache_path.py scratch results/r4)
test -d "$VLLM_CACHE_ROOT/torch_compile_cache"
d=results/r4/$1
for port in 8100 8101 8102 8111; do if curl -sf --max-time 4 http://127.0.0.1:$port/health;then exit 17;fi;done
mkdir "$d"
date
python eight/runmeta.py "$d"
hy-smi >"$d/before"
export TRITON_CACHE_DIR=$VLLM_CACHE_ROOT/kernels
mkdir -p "$TRITON_CACHE_DIR"
jobs=()
names=()
start_case(){
 local gpu=$1
 local name=$2
 local file=$3
 local limit=$4
 shift 4
 HIP_VISIBLE_DEVICES="$gpu" timeout -k 15 "$limit" python -Bu "eight/$file.py" "$d/$name.json" "$@" >"$d/$name.log" 2>&1 </dev/null &
 jobs+=($!)
 names+=("$name")
}
if [ "${QSA:-1}" = 1 ];then
 start_case 0 window window_probe 480
 start_case 1 sparse sparse_probe 540
fi
if [ "${MOE:-1}" = 1 ];then
 start_case 2 tp_dec moe_probe 600 tp 1 4 8 16 32 48
 start_case 3 tp_mini moe_probe 600 tp 64 96 128 256 384
 start_case 4 tp_mid moe_probe 600 tp 512 528 768 1024 1056
 start_case 5 tp_long moe_probe 600 tp 1584 2048 2112 4224
 start_case 6 dp_dec moe_probe 600 dp 4 8 16 32 64 96 128
 start_case 7 dp_long moe_probe 600 dp 256 512 1056 2048 4096
fi
for i in "${!jobs[@]}";do
 name=${names[$i]}
 if wait "${jobs[$i]}" && grep -q '^verified' "$d/$name.log";then
  echo "$name passed"
  touch "$d/$name.done"
 else
  echo "$name failed"
  tail -6 "$d/$name.log" |cut -c1-154
 fi
 date
done
if [ "${QSA:-1}" = 1 ];then
 if HIP_VISIBLE_DEVICES=0 timeout -k 15 340 python -Bu eight/qsa_rows.py "$d/rows.json" >"$d/rows.log" 2>&1 && grep -q '^verified' "$d/rows.log";then
  touch "$d/rows.done"
  echo "rows passed"
 else
  echo "rows failed"
  tail -5 "$d/rows.log" |cut -c1-127
 fi
 date
fi
hy-smi >"$d/after"
touch "$d/kernels.done"
