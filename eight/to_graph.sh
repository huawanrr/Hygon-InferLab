set -euo pipefail
root=results/r4
old=$1
name=$2
date
test -f "$root/$old/smoke.done"
test ! -e "$root/$name"
test ! -e "$root/$name-store"
python eight/stop.py "$old"
date
if [ -f "$root/$old-store/master.pid" ];then python eight/master.py "$root/$old-store" stop;fi
bash eight/hgraph.sh "$name" >"$root/$name.log" 2>&1
date
