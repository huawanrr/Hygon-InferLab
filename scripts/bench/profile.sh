set -eu
ulimit -c 0
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD"
export MASTER_ADDR=127.0.0.1 MASTER_PORT=19877 WORLD_SIZE=4
out=$1
mkdir -p "$out"
for rank in 1 2 3; do
 RANK=$rank timeout 150 python scripts/bench/overlap.py >"$out/rank$rank.txt" 2>&1 &
 pids[$rank]=$!
done
RANK=0 timeout 160 hipprof --hip-trace --rccl-trace --output-type 0 -o "$out/timing" python scripts/bench/overlap.py >"$out/rank0.txt" 2>&1
for pid in "${pids[@]}"; do wait "$pid"; done
echo finished
