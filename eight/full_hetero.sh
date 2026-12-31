set -euo pipefail
ulimit -c 0
name=$1
root=results/r4
d=$root/$name
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
export VLLM_CACHE_ROOT=$(python eight/cache_path.py scratch "$root")
test -d "$VLLM_CACHE_ROOT/torch_compile_cache"
export BW_HET_PROFILE=${BW_HET_PROFILE:-core}
export BW_FRONTIER_COST=${BW_FRONTIER_COST:-1}
case "$BW_FRONTIER_COST" in 0|1) ;; *) exit 64;; esac
case "$BW_HET_PROFILE" in
 core) export BW_EPLB=0;;
 balance) export BW_EPLB=1;;
 mtp) export BW_EPLB=1 BW_VERIFY_LIMIT=${BW_VERIFY_LIMIT:-32};;
 *) exit 6;;
esac
export BW_HP_BATCH=${BW_HP_BATCH:-8448} BW_HD_BATCH=${BW_HD_BATCH:-8192}
export BW_STORE_ASYNC=1 BW_STORE_VERIFY=0 BW_STEPS=1 BW_QOS=1 BW_COLD=${BW_COLD:-1}
export BW_WINDOW=1 BW_WINDOW_PROVE=1 BW_QSA_TILE=0,4 BW_QSA_CHECK=1
export BW_BRIDGE_ASYNC=1 BW_LAYER_CHECK=${BW_LAYER_CHECK:-1} BW_LONG_TIER=1 BW_EP_LOG=1 BW_RANK_CHECK=1 BW_PREFETCH_MIB=2048
if ! test -f "$d/ready";then
 test ! -e "$d"
 bash eight/hgraph.sh "$name" >"$root/$name.log" 2>&1
fi
if [ "${BW_FOCUSED:-0}" = 1 ];then
 test "${BW_FIRST:-0}" = 1
 test -e "$d/focused.done"
 if ! test -f "$d/idle.done";then
  python -Bu eight/idle_probe.py "$d" first_idle first >"$d/first_idle.log" 2>&1
  grep -q 'verified 16' "$d/first_idle.log"
  python eight/placement.py "$d" numa_start.json
  touch "$d/idle.done" "$d/front_tier.done"
 fi
 if [ "${CHECK_ONLY:-0}" = 1 ];then exit 0;fi
 test -e "$d/front_smoke.done"
else
 test -e "$d/smoke.done"
fi
test "$(grep -c 'BW_BRIDGE_ASYNC' "$d/8101.log")" -eq 4
if [ "${BW_FOCUSED:-0}" != 1 ];then test -s "$d/rank_early.json";fi
if ! test -e "$d/idle.done";then
 date
 python -Bu eight/idle_probe.py "$d" idle_probe >"$d/idle_probe.log" 2>&1
 grep -q 'verified 16' "$d/idle_probe.log"
 python eight/placement.py "$d" numa_start.json
 date
 touch "$d/idle.done"
fi
if [ "$BW_EPLB" = 1 ] && ! test -f "$d/expert_early.json";then
 python -Bu eight/expert_probe.py "$d" early
fi
if [ "${SHORT_HET:-1}" = 1 ] && ! test -f "$d/both/c16.json";then
 bash eight/variant.sh "$name" both 0 16 32
 for c in 16 32;do python eight/hetero_check.py "$d" "c$c";done
 date
fi
if [ "${CHECK_ONLY:-0}" = 1 ];then exit 0;fi
if [ "${BW_FIRST:-0}" = 1 ];then
 python eight/short_gate.py "$d" "${SHORT_SET:-first}"
fi
for stage in ${STAGES:-B1 B2 B3 B4 B5};do
 job=long_$stage
 if test -s "$d/$job.tier.json";then continue;fi
 date
 if ! test -e "$d/$job.done";then
  route=both
  if [ "${BW_FIRST:-0}" = 1 ];then route=first;export INTERLEAVE=1;fi
  TRACE_STAGE=$stage BASE=$root/dual/long8.jsonl bash eight/long.sh "$name" "$route" "$job" >"$d/$job.log" 2>&1
 fi
 python eight/long_parts.py "$d" "$job" >"$d/$job.parts.log"
 python eight/tier_audit.py "$d" "$job"
 python eight/placement.py "$d" numa_$stage.json
 date
done
if ! test -f "$d/rank_late.json";then
 python -u eight/rank_drift.py "$d/rank_late.json" >"$d/rank_late.log" 2>&1
fi
if [ "$BW_EPLB" = 1 ] && ! test -f "$d/expert_late.json";then
 python -Bu eight/expert_probe.py "$d" late
fi
date
touch "$d/all_stages.done"
