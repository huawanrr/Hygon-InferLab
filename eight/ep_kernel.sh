set -euo pipefail
ulimit -c 0
export OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES=4 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES VLLM_TUNED_CONFIG_FOLDER
d=results/r4/$1
mkdir "$d"
python eight/runmeta.py "$d"
date
timeout 1200 python -Bu eight/ep_kernel.py "$d" "${2:-0}"
date
