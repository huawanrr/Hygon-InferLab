set -euo pipefail
ulimit -c 0
name=$1
kind=$2
d=results/r4/$name
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export LIVE=1 SESSIONS=8 GAP=1
unset TRACE_STAGE INTERLEAVE BW_POLICY BASE BENCH_JOIN BENCH_CHUNK
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$PWD/eight:$PYTHONPATH"
python -B "$here/live_manifest.py" "$d"
verify=(--expect live)
probe=smoke_live
if [ "$kind" = B1 ];then probe=smoke_live_B1;fi
case "$kind" in
 dual|ep8) route=$kind;job=long_live;test -e "$d/ready";;
 B1|B5)
  route=first
  job=long_live_$kind
  test -s "$d/first/gate.json"
  python eight/short_gate.py "$d" first
  export TRACE_STAGE=$kind INTERLEAVE=1
  verify+=(--retire)
  ;;
 *) exit 21;;
esac
test ! -e "$d/$job.jsonl.generated"
test -s "$d/$probe.audit.json"
python -B -c 'import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from live_probe import check;check(Path(sys.argv[2]),sys.argv[3])' "$here" "$d" "$kind"
date
if ! test -e "$d/$job.done";then bash eight/long.sh "$name" "$route" "$job" >"$d/$job.log" 2>&1;fi
python -Bu "$here/verify_history.py" "${verify[@]}" "$d/$job.jsonl"
if [ "$route" = first ];then
 python eight/long_parts.py "$d" "$job" >"$d/$job.parts.log"
 python eight/tier_audit.py "$d" "$job"
fi
date
