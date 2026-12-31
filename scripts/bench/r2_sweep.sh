set -eu
base=results/r2
mode=$1
dir=$2
variant=$3
url=http://127.0.0.1:8102
for span in 0 60; do
 dest=$base/$mode
 if [ "$span" = 60 ]; then dest=${dest}_gap;fi
 for c in 16 32; do
  if test ! -f "$dest/c$c.json"; then
   BW_VARIANT=$variant bash scripts/bench/compare.sh "$dest" "$url" "$span" "$c"
  fi
  python scripts/bench/trace_parts.py "$dir" "$dest"
  python scripts/bench/r2_stats.py "$base"
 done
done
echo complete
