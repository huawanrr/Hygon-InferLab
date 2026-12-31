set -euo pipefail
ulimit -c 0
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon" PYTHONDONTWRITEBYTECODE=1
export BW_BOUNDARY=1 BW_TOPK=canonical BW_FIRST=1 BW_STEPS=1 BW_D_STEPS=1 BW_HYBRID_REUSE=1
export BW_WINDOW=1 BW_WINDOW_PROVE=1 BW_QOS=1 BW_KEEP=1
name=$1
d=results/r4/$name
for p in 8100 8101;do
 test ! -e "eight/$name.$p"
 cp "eight/wide.$p" "eight/$name.$p"
 printf '%s\n' --enforce-eager >>"eight/$name.$p"
done
date
bash eight/serve.sh "$name" pd
for p in 8100 8101;do grep -q 'BW_BOUNDARY ' "$d/$p.log";done
date
python -Bu eight/boundary_check.py "$d" checkpoints
date
touch "$d/probes.done"
