set -euo pipefail
name=$1
d=results/r4/$name
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
export BW_QOS=1 BW_FIRST=1 BW_KEEP=1 BW_COLD=${BW_COLD:-1}
export BW_TOPK=${BW_TOPK:-canonical}
if [ -n "${BW_PROFILE_NAME:-}" ];then
 for p in 8100 8101; do test -f "eight/$BW_PROFILE_NAME.$p";test ! -f "eight/$name.$p";cp "eight/$BW_PROFILE_NAME.$p" "eight/$name.$p";done
fi
ulimit -c 0
SMOKE_ONLY=1 bash eight/pd.sh "$name"
if ! python -Bu eight/recheck.py "$d/stream.json" both >"$d/stream.log" 2>&1;then
 python -c 'import json,sys; assert len(json.load(open(sys.argv[1])))==8' "$d/stream.json"
 echo stream-mismatch
fi
for variant in ${CANDIDATES:-admit spill lane};do
 BW_POLICY=active bash eight/variant.sh "$name" "$variant" 0 ${CLIENTS:-16 32}
done
date
touch "$d/limit.done"
