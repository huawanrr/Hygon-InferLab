set -euo pipefail
ulimit -c 0
root=results/r4
name=$1
d=$root/$name
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export BW_HYBRID_REUSE=1 BW_D_STEPS=1 BW_STEPS=1 BW_QOS=1 BW_COLD=1 BW_FIRST=1 BW_KEEP=1 BW_TOPK=canonical
export BW_WINDOW=1 BW_WINDOW_PROVE=1
if [ -z "${BW_QSA_FIXED:-}" ];then export BW_QSA_TILE=0,4 BW_QSA_CHECK=1;fi
for p in 8100 8101;do
 test ! -e "eight/$name.$p"
 cp "eight/${BW_PROFILE_NAME:-wide}.$p" "eight/$name.$p"
done
date
SMOKE_ONLY=1 bash eight/pd.sh "$name"
for p in 8100 8101;do grep -q 'BW_STEP_TIMER' "$d/$p.log";done
grep -q 'BW_HYBRID_LOOKUP' "$d/8101.log"
date
MULTI=tail1 QUALITY=tail1 bash eight/assess.sh "$name"
python eight/tail_check.py "$d" multi_tail1.json
if ! python -Bu eight/recheck.py "$d/stream.json" tail1 >"$d/stream.log" 2>&1;then
 python -c 'import json,sys;assert len(json.load(open(sys.argv[1])))==8' "$d/stream.json"
 echo stream-mismatch
fi
date
touch "$d/check.done"
for v in ${CANDIDATES:-tail1};do
 BW_POLICY=active bash eight/variant.sh "$name" "$v" 0 16 32
 python eight/tail_check.py "$d" "$v/c16.parts.json" "$v/c32.parts.json"
done
date
touch "$d/limit.done"
