set -euo pipefail
name=$1
n=${2:-8}
d=results/r4/$name
test -f "$d/idle.done"
for stage in B2 B5;do
 if [ "$stage" = B2 ];then modes="sync-check sync async-check async";else modes="async async-check sync sync-check";fi
 for mode in $modes;do
  tag=archive_$mode
  if ! test -e "$d/${tag}_${stage}_c$n/cycle.json";then BENCH_ARCHIVE=$mode bash eight/matrix.sh "$name" "$n" "$tag" "$stage";fi
 done
done
date
touch "$d/archive_c$n.done"
