set -euo pipefail
name=$1
d=results/r4/$name
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench"
bash eight/serve.sh "$name" dual
url=http://127.0.0.1:8100,http://127.0.0.1:8101
python -u four/isolated.py "$d" "$url" --performance-only > "$d/quality.log" 2>&1
bash four/compare.sh "$d/burst" "$url" 0 16 32
bash four/compare.sh "$d/gap" "$url" 60 16 32
for a in "$d"/{burst,gap}/c{16,32}.json; do python eight/audit.py "$a";done
date
touch "$d/short.done"
