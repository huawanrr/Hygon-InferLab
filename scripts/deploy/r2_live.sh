set -eu
ulimit -c 0
export BW_PLE_TRACE=1 BW_ASYNC=1 OMP_NUM_THREADS=1 BW_VARIANT=legacy
base=results/r2
dir=$base/live
test ! -e "$dir"
python scripts/deploy/configure.py "$dir"
touch "$dir/use_ipc"
python scripts/deploy/transition.py none "$dir"
python scripts/bench/compare_tokens.py "$dir/parity.json" both
url=http://127.0.0.1:8102
for mode in legacy both; do
 BW_VARIANT=$mode bash scripts/bench/compare.sh "$base/${mode}_probe" "$url" 0 4
done
python scripts/bench/trace_parts.py "$dir" "$base"/*_probe
echo ready
