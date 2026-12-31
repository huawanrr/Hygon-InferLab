set -eu
ulimit -c 0
base=results/r2
dir=$base/retained
export BW_PLE_TRACE=1 BW_ASYNC=1 BW_VARIANT=both OMP_NUM_THREADS=1
python scripts/deploy/configure.py "$dir"
touch "$dir/use_ipc" "$dir/retain_ple"
python scripts/deploy/transition.py none "$dir"
url=http://127.0.0.1:8102
bash scripts/bench/compare.sh "$base/retain_probe" "$url" 0 4
python scripts/bench/trace_parts.py "$dir" "$base/retain_probe"
bash scripts/bench/r2_sweep.sh retain "$dir" both
python scripts/bench/compare_tokens.py "$dir/diagnostics.json" both
python scripts/bench/parity.py "$dir" both || echo strict_comparison_failed
python scripts/bench/trace_parts.py "$dir" "$base/retain_probe" "$base/retain" "$base/retain_gap"
echo done
