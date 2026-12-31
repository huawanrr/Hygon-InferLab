set -euo pipefail
ulimit -c 0
name=$1
d=results/r4/$name
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
test -e "$d/ready"
for port in 8100 8101 8102;do curl -sf --max-time 5 "http://127.0.0.1:$port/health";done
date
for v in ${EXTRA:-};do BW_POLICY=active bash eight/variant.sh "$name" "$v" 0 ${CLIENTS:-16 32}; done
for v in ${GAPS:-};do BW_POLICY=active bash eight/variant.sh "$name" "$v" 60 ${CLIENTS:-16 32}; done
for v in ${MULTI:-};do
 BW_POLICY=active python -Bu eight/continuation_check.py "$d" "$v" "multi_$v" >"$d/multi_$v.log" 2>&1
 tail -1 "$d/multi_$v.log"
 date
done
for v in ${QUALITY:-};do
 bash eight/quality.sh "$name" "$v" "quality_$v" >"$d/quality_$v.log" 2>&1
 tail -2 "$d/quality_$v.log"
 cat "$d/quality_$v.verdict"
 date
done
for v in ${FIXED:-};do
 BASE=results/r4/dual/long8.jsonl BW_POLICY=active bash eight/long.sh "$name" "$v" "long_$v" >"$d/long_$v.log" 2>&1
 python eight/long_parts.py "$d" "long_$v"
 date
done
for v in ${FREE:-};do
 LIVE=1 BW_POLICY=active bash eight/long.sh "$name" "$v" "long_live_$v" >"$d/long_live_$v.log" 2>&1
 python eight/long_parts.py "$d" "long_live_$v"
 date
done
date
echo assessment_finished
