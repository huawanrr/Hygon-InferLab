set -eu
name=$1
variant=$2
label=$3
d=results/r4/$name
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench"
test ! -f "$d/$label.json"
test ! -e "$d/parity_$variant.json"
python -Bu scripts/bench/compare_tokens.py "$d/$label.json" "$variant"
if python -Bu scripts/bench/parity.py "$d" "$variant" >"$d/$label.reused.log" 2>&1;then
 echo pass >"$d/$label.verdict"
else
 test -s "$d/parity_$variant.json"
 python -c 'import json,sys; assert len(json.load(open(sys.argv[1])))==4' "$d/parity_$variant.json"
 echo fail >"$d/$label.verdict"
fi
date
