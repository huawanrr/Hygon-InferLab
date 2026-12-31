set -eu
export PYTHONPATH=/tmp/bwmoon
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=1
for hint in auto hip; do
 for isolation in split all; do
  args=(tcp)
  if [ "$hint" = hip ]; then args+=(hip); else args+=(""); fi
  if [ "$isolation" = split ]; then args+=(split); fi
  MC_USE_HIP_IPC=1 timeout 65 python scripts/bench/transfer_probe.py "${args[@]}" >"results/link_${hint}_${isolation}.txt" 2>&1 || echo "failed $hint $isolation"
 done
done
echo finished
