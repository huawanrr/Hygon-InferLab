set -eu
name=$1
d=results/r4/$name
test -e "$d/short.done"
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/scripts/bench"
for v in suffix stripe2 elastic;do
 if [ "$v" = suffix ];then
  bash eight/variant.sh "$name" "$v" 0 4 16
 else
  bash eight/variant.sh "$name" "$v" 0 16
 fi
done
python - "$d" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
scores={}
for v in ("suffix","stripe2","elastic"):
    result=json.loads((root/v/"c16.audit.json").read_text())
    parts=json.loads((root/v/"c16.parts.json").read_text())["summary"]["follow"]
    if parts["ppd"]==0:continue
    scores[v]=(result["tpot99"]<45 and result["follow95"]<1.5,result["good_tps"],result["good_rps"],-result["follow95"])
print("SCREEN",scores)
if scores:(root/"selected").write_text(max(scores,key=scores.get))
PY
test -f "$d/selected"
v=$(cat "$d/selected")
bash eight/variant.sh "$name" "$v" 0 32
touch "$d/screen.done"
