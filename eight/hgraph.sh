set -euo pipefail
name=$1
root=results/r4
d=$root/$name
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
export BW_BRIDGE_CACHE=1 BW_D_GRAPH=1 BW_TOPK=canonical BW_KEEP=1 BW_STORE=1 BW_RUN_PROBE=1
export BW_NUMA=${BW_NUMA:-2,2,5,5} BW_STORE_MIB=8192 PEER_CHECK=$root/peer_tcp
export BW_PACK=${BW_PACK:-1}
export BW_STAGING_MIB=192 BW_TTL=15
ulimit -c 0
test ! -d "$d"
for p in 8100 8101 8102;do if curl --max-time 3 -sf http://127.0.0.1:$p/health;then exit 10;fi;done
python eight/master.py "$d-store" start
date
if [ "$BW_PACK" = 1 ];then
 BW_STAGING_MIB=48 HIP_VISIBLE_DEVICES=4 timeout 155 python -u eight/packet_test.py "$d-store/pack.json" 2 gpu >"$d-store/pack.log" 2>&1
 grep -q 'packet verified' "$d-store/pack.log"
 export BW_COST_PROFILE=$PWD/$d-store/cost.json
 python eight/calibrate.py "$root/het" "$d-store/pack.json" "$BW_COST_PROFILE"
fi
date
bash eight/hetero.sh "$name"
date
