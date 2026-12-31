set -euo pipefail
ulimit -c 0
name=$1
d=results/r4/$name
export PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
export BW_FIRST=1 BW_HET_PROFILE=${BW_HET_PROFILE:-core} BW_PROF=1 BW_NUMA=${BW_NUMA:-bind:2,2,5,5}
test ! -e "$d/front.done"
if ! test -f "$d/idle.done";then CHECK_ONLY=1 SHORT_HET=0 bash eight/full_hetero.sh "$name";fi
test "$(grep -c 'BW_HYBRID_LOOKUP 1056' "$d/8101.log")" -eq 4
test "$(grep -c 'BW_BRIDGE_ASYNC' "$d/8101.log")" -eq 4
test "$(grep -c 'BW_PREFILL_INTERLEAVE' "$d/8100.log")" -eq 1
test "$(grep -c 'BW_STORE_BOUND' "$d/8101.log")" -eq 4
test "$(grep -c 'BW_RECEIVER_PRIORITY' "$d/8101.log")" -eq 4
test "$(grep -c 'BW_ARCHIVE_PRIORITY' "$d/8101.log")" -eq 4
for path in "${@:2}";do
 date
 echo "$path"
 for p in 8100 8101 8102;do curl -fs --max-time 4 "http://127.0.0.1:$p/health";done
 case "$path" in
 tier) python -Bu eight/idle_probe.py "$d" first_idle first >"$d/first_idle.log" 2>&1;tail -1 "$d/first_idle.log";;
 edges) python -Bu eight/edge_probe.py "$d" >"$d/edge.log" 2>&1;tail -1 "$d/edge.log";;
 samples) BW_DIAG_DP=0 python -Bu scripts/bench/compare_tokens.py "$d/first_check.json" first;python -Bu eight/answer_check.py "$d" first_answers 0 first >"$d/first_answers.log" 2>&1;tail -1 "$d/first_answers.log";;
 compare) bash eight/variant.sh "$name" both 0 16 32;for c in 16 32;do python eight/hetero_check.py "$d" "c$c";done;;
 smoke) bash eight/variant.sh "$name" first 0 4;python eight/front_check.py "$d" first c4;;
 short) bash eight/variant.sh "$name" first 0 16 32;for c in 16 32;do python eight/front_check.py "$d" first "c$c";done;;
 gap) bash eight/variant.sh "$name" first 60 16 32;for c in 16 32;do python eight/front_check.py "$d" first_gap "c$c";done;;
 priority) python -Bu eight/priority_probe.py "$d" both >"$d/priority_both.log" 2>&1;tail -4 "$d/priority_both.log";;
 queue) INTERLEAVE=1 BASE=results/r4/dual/long8.jsonl bash eight/long.sh "$name" first long_first_yield >"$d/long_first_yield.log" 2>&1;python eight/long_parts.py "$d" long_first_yield;python eight/front_check.py "$d" . long_first_yield;;
 long) BASE=results/r4/dual/long8.jsonl bash eight/long.sh "$name" first long_first >"$d/long_first.log" 2>&1;python eight/long_parts.py "$d" long_first;python eight/front_check.py "$d" . long_first;;
 *) exit 21;;
 esac
 touch "$d/front_$path.done"
done
date
