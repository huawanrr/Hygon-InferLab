set -euo pipefail
ulimit -c 0
dst=$(mktemp -d /tmp/bw-check-uring.XXXXXXXX)
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$dst:$PWD"
include=$(python -c 'import importlib.util,pathlib;print(pathlib.Path(importlib.util.find_spec("torch").origin).parent/"include")')
test -f "$include/pybind11/pybind11.h"
flags=()
if [ "${BW_COLD_FAULT:-0}" = 1 ];then flags+=(-DBW_COLD_FAULT);fi
if [ "${BW_COLD_ASAN:-0}" = 1 ];then flags+=(-fsanitize=address -fno-omit-frame-pointer);fi
nice -n 15 g++ "${flags[@]}" -O1 -std=c++17 -I"$include" $(python3-config --includes) -shared -fPIC vllm_patches/cold_store.cpp -o "$dst/cold_store$(python3-config --extension-suffix)" -pthread
if [ "${BW_COLD_ASAN:-0}" = 1 ];then
 export LD_PRELOAD="$(g++ -print-file-name=libasan.so):$(g++ -print-file-name=libstdc++.so)"
 export ASAN_OPTIONS=detect_leaks=0:halt_on_error=1
fi
timeout 45 python -B eight/cold_check.py
