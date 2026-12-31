set -eu
export OMP_NUM_THREADS=1
root=results/r2
dir=$root/live
until grep -q 'PD verified' "$root/live.log";do
 if grep -q Traceback "$root/live.log";then exit 1;fi
 sleep 2
done
url=http://127.0.0.1:8102
for variant in legacy both;do
 BW_VARIANT="$variant" bash scripts/bench/compare.sh "$root/${variant}_probe" "$url" 0 4
done
python scripts/bench/trace_parts.py "$dir" "$root/legacy_probe" "$root/both_probe"
bash scripts/bench/r2_sweep.sh both "$dir" both
python scripts/bench/compare_tokens.py "$dir/diagnostics.json" both
echo done
