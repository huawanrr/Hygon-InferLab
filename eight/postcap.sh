set -euo pipefail
ulimit -c 0
name=$1
pid=$2
d=results/r4/$name
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
while kill -0 "$pid" 2>/dev/null && ! test -e "$d/next.done";do sleep 4;done
test -e "$d/next.done"
test -e "$d/limit.done"
date
for p in 8100 8101 8102;do curl -sf --max-time 5 "http://127.0.0.1:$p/health";done
BW_POLICY=active LABEL=warm_admit bash eight/variant.sh "$name" admit 0 16 32
EXTRA="${EXTRA:-pipelined}" GAPS=admit MULTI=admit QUALITY=admit bash eight/assess.sh "$name"
date
touch "$d/assessed"
