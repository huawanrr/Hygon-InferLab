set -euo pipefail
ulimit -c 0
name=$1
shift
d=results/r4/$name
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/scripts/bench:$PWD/benchmarks/trace_replayer:/tmp/bwmoon"
export BENCH_FIRST=1 BENCH_ARCHIVE=async
test -e "$d/front_tier.done"
for key in "$@";do
 date
 echo "$name" "$key"
 for port in 8100 8101 8102;do curl -fs --max-time 5 "http://127.0.0.1:$port/health";done
 case "$key" in
 samples|gap)
  if ! test -f "$d/front_$key.done";then bash eight/front.sh "$name" "$key";fi
  ;;
 history)
  for j in "$d"/long_B?.done;do
   test -e "$j"
   base=${j%.done}
   if ! test -e "$base.history.json";then python -Bu eight/verify_history.py "$base.jsonl";fi
  done
  ;;
 cycle|stack)
  stages="B1 B2 B3 B4 B5"
  if [ "$key" = stack ];then stages=B5;fi
  for n in 8 16;do
   for stage in $stages;do
    test -f "$d/cycle_${stage}_c$n/done" || bash eight/matrix.sh "$name" "$n" cycle "$stage"
   done
  done
  ;;
 compact)
  for stage in B3 B4;do
   target=compact_${stage}_c64
   if ! test -e "$d/$target/done";then
    python -Bu eight/cycle.py "$d" "$stage" 64 "$target" compact >"$d/$target.log" 2>&1
   fi
   tail -1 "$d/$target.log"
  done
  ;;
 sweep)
  if ! test -f "$d/sweep/done";then python -Bu eight/sweep.py "$d" sweep 3 >"$d/sweep.log" 2>&1;fi
  tail -2 "$d/sweep.log"
  ;;
 ep)
  if ! test -e "$d/expert_early.json";then python -Bu eight/expert_probe.py "$d" early;fi
  test -f "$d/ep_profile_8/done" || python -Bu eight/ep_profile.py "$d" 8
  ;;
 epcheck)
  test -s "$d/expert_late.json" || python -Bu eight/expert_probe.py "$d" late
  ;;
 profile)
  for mode in simple packed;do
   test -s "$d/profile_$mode/device.json" || bash eight/profile.sh "$name" "$mode"
  done
  ;;
 cross)
  if ! test -f "$d/cross/done";then python -Bu eight/cross_probe.py "$d" cross grid 2 >"$d/cross.log" 2>&1;fi
  tail -2 "$d/cross.log"
  ;;
 final)
  python -Bu eight/placement.py "$d" numa_final.json
  python -Bu eight/lifetime.py "$d" final
  ;;
 *) exit 31;;
 esac
 echo "completed" "$key"
done
date
