set -euo pipefail
ulimit -c 0
root=results/r4
previous=$1
pid=$2
name=${3:-cap}
d=$root/$name
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon" PYTHONDONTWRITEBYTECODE=1
test ! -e "$d"
while kill -0 "$pid" 2>/dev/null;do
 if test -s "$root/$previous/long8.parts.json";then break;fi
 sleep 6
done
test -e "$root/$previous/extra.done"
test -e "$root/$previous/long8.done"
test -s "$root/$previous/long8.parts.json"
date
python eight/stop.py "$previous"
python eight/master.py "$root/$previous-store" stop
date
if [ "${RELOCATE:-0}" = 1 ];then
 python eight/cache_path.py stage d3f119d0d3
 python eight/cache_path.py cutover d3f119d0d3
fi
export VLLM_CACHE_ROOT=$(python eight/cache_path.py scratch "$root")
test -d "$VLLM_CACHE_ROOT/torch_compile_cache"
date
BW_PROF=1 CANDIDATES="${CANDIDATES:-admit spill lane}" bash eight/limit.sh "$name" >"$root/$name.log" 2>&1
date
if ! python -Bu eight/device_times.py "$d/profile8100" 8100 >"$d/profile.log" 2>&1;then
 echo profile_failed
 tail -6 "$d/profile.log"
fi
date
touch "$d/next.done"
