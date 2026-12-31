set -euo pipefail
ulimit -c 0
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
export VLLM_CACHE_ROOT=$(python eight/cache_path.py scratch results/r4)
test -d "$VLLM_CACHE_ROOT/torch_compile_cache"
export TRITON_CACHE_DIR=$VLLM_CACHE_ROOT/kernels
d=results/r4/$1
for p in 8100 8101 8102 8111;do if curl -sf --max-time 3 "http://127.0.0.1:$p/health";then exit 18;fi;done
mkdir "$d"
date
python eight/runmeta.py "$d"
hy-smi >"$d/before"
names=(${PROBES:-small large thin dp long dplong short dpthin})
test "${#names[@]}" -le 8
jobs=()
for i in "${!names[@]}";do
 name=${names[$i]}
 HIP_VISIBLE_DEVICES=$i timeout -k 15 390 python -Bu eight/fixed_probe.py "$d/$name.json" "$name" >"$d/$name.log" 2>&1 </dev/null &
 jobs+=($!)
done
for i in "${!jobs[@]}";do
 name=${names[$i]}
 if wait "${jobs[$i]}" && grep -q '^verified' "$d/$name.log";then
  touch "$d/$name.done"
  echo "$name passed"
 else
  echo "$name failed"
  tail -6 "$d/$name.log"|cut -c1-159
 fi
 date
done
hy-smi >"$d/after"
touch "$d/fixed.done"
