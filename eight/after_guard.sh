set -euo pipefail
root=results/r4
name=$2
while kill -0 "$1" 2>/dev/null; do
 if [ -e "$root/guard/screen.done" ];then break;fi
 sleep 2
done
test -e "$root/guard/screen.done"
test -e "$root/guard/guard.done"
test ! -e "$root/$name"
date
python eight/stop.py guard
python eight/master.py "$root/guard-store" stop
date
PEER_CHECK="$root/peer_tcp" BW_TOPK=canonical bash eight/hetero.sh "$name" >"$root/$name.log" 2>&1
date
