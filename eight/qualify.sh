set -euo pipefail
ulimit -c 0
name=$1
d=results/r4/$name
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench:/tmp/bwmoon" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
test -s "$d/c32.bridge.json"
test -f "$d/idle.done"
for c in 16 32;do python eight/hetero_check.py "$d" "c$c";done
for probe in "${@:2}";do
 date
 echo "$probe"
 for port in 8100 8101 8102;do curl --max-time 5 -fs "http://127.0.0.1:$port/health";done
 case "$probe" in
 trajectory) python -Bu eight/trajectory_layers.py "$d" trajectory >"$d/trajectory.log" 2>&1;;
 fault) python -Bu eight/fault_probe.py "$d" fault >"$d/fault.log" 2>&1;;
 answers) python -Bu eight/answer_check.py "$d" answers >"$d/answers.log" 2>&1;;
 chat) python -Bu eight/messages_probe.py "$d" chat >"$d/chat.log" 2>&1;;
 gap) bash eight/variant.sh "$name" both 60 16 32;;
 sweep) python -Bu eight/sweep.py "$d" sweep 3 >"$d/sweep.log" 2>&1;;
 cycles) bash eight/matrix.sh "$name" 8 cycle B1 B2 B3 B4 B5; bash eight/matrix.sh "$name" 16 cycle B5 B4 B3 B2 B1;;
 archive) bash eight/archive_ab.sh "$name" 8;;
 cross) python -Bu eight/cross_probe.py "$d" cross grid 2 >"$d/cross.log" 2>&1;;
 *) exit 21;;
 esac
 touch "$d/${probe}.done"
done
date
