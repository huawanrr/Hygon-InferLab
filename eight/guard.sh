set -euo pipefail
ulimit -c 0
root=results/r4
name=$1
store=$2
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
export BW_FIRST=1 BW_KEEP=1
if [ "$store" = 1 ]; then
 python eight/master.py "$root/$name-store" start
 export BW_STORE=1
fi
SMOKE_ONLY=1 bash eight/pd.sh "$name"
d=$root/$name
for p in 8100 8101; do
 grep -q 'BW_GUARD' "$d/$p.log"
 grep -q 'BW_EXPERIMENT vllm.v1.engine.input_processor' "$d/$p.log"
 if [ -n "${BW_TOPK:-}" ];then grep -q 'BW_EXPERIMENT vllm.models.qwen4_exp.amd.ops.qsa' "$d/$p.log";fi
done
bash eight/quality.sh "$name" first first_check
bash eight/variant.sh "$name" first 0 4
BW_POLICY=active LABEL=active bash eight/variant.sh "$name" stripe2 0 4
if [ "$store" = 1 ];then
 python -u eight/tier_test.py "$d" 1 1 tier1
 python -u eight/tier_test.py "$d" 8 6 tier8
fi
touch "$d/guard.done"
