set -eu
ulimit -c 0
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
root=results/r4
test ! -e "$root/retain"
test ! -e "$root/peer"
test ! -e "$root/topk.log"
while kill -0 "$1" 2>/dev/null;do sleep 4;done
test -f "$root/dual/long8.done"
date
python eight/stop.py dual
date
if HIP_VISIBLE_DEVICES=0 timeout 160 python -u eight/topk_probe.py "$root/topk.json" >"$root/topk.log" 2>&1; then
 echo qsa_pass
else
 echo "probe failure $?"
fi
date
if HIP_VISIBLE_DEVICES=4,5,6,7 timeout -k 15 220 python -u eight/peer_test.py "$root/peer" >"$root/peer.log" 2>&1; then
 echo peer_pass
else
 echo "peer failure $?"
fi
date
bash eight/pd.sh retain >"$root/retain.log" 2>&1
date
