set -euo pipefail
ulimit -c 0
d=results/r4/$1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon"
test -f "$d/idle.done"
for stage in "${@:2}";do
 case "$stage" in
  simple|packed) key=profile_$stage;;
  *) exit 2;;
 esac
 date
 python -B eight/device_trace.py "$d" "$key" before
 python -Bu eight/cross_probe.py "$d" "$key" "$key" >"$d/$key.log" 2>&1
 python -Bu eight/device_trace.py "$d" "$key" after
 date
done
