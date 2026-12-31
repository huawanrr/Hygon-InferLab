set -euo pipefail
ulimit -c 0
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
export BW_PROFILE_NAME=${BW_PROFILE_NAME:-wide} BW_D_STEPS=1 BW_STEPS=1 BW_WINDOW=1 BW_WINDOW_PROVE=1
export BW_D_CADENCE=1 BW_TOPK=canonical BW_FIRST=1 BW_KEEP=1 BW_QOS=1
name=$1
d=results/r4/$name
export CANDIDATES=${CANDIDATES:-cad14}
bash eight/limit.sh "$name"
grep -q "BW_D_CADENCE " "$d/8101.log"
grep -q '"kind":"cadence"' "$d/8101.log"
python -B eight/check_cadence.py "$d"
date
touch "$d/cadence.done"
