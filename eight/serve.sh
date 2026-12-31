set -euo pipefail
ulimit -c 0
name=$1
kind=$2
d=results/r4/$name
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 BW_MATCHED_TP=4
unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES VLLM_KV_CACHE_LAYOUT
export PYTHONPATH="$PWD:/tmp/bwmoon:${PYTHONPATH:-}"
export BW_PLE_TRACE=1 BW_ASYNC=1 BW_VARIANT=both
for port in 8100 8101 8102; do
 if curl -sf --max-time 3 "http://127.0.0.1:$port/health"; then exit 20; fi
done
mkdir "$d"
echo $$ > "$d/serve.pid"
for i in {1..600}; do
 grep -q '33 shards and tokenizer present' results/r4/stage.log && break
 if grep -q Traceback results/r4/stage.log; then exit 1; fi
 sleep 2
done
test -f /dev/shm/models/qwen4-35b-a3b/config.orig.json
python scripts/deploy/stage.py
python eight/runmeta.py "$d"
hy-smi > "$d/before"
case "$kind" in
 pd)
  python scripts/deploy/configure.py "$d"
  touch "$d/use_ipc" "$d/retain_ple"
  export BW_FEEDBACK=$(mktemp -d /dev/shm/bwfb.XXXXXXXX)
  echo "$BW_FEEDBACK" > "$d/feedback"
  ;;
 dual) ;;
 *) exit 2;;
esac
for p in 8100 8101; do
 if test -f "eight/$name.$p";then cp "eight/$name.$p" "$d/$p.extra";fi
done
date
bash scripts/deploy/pair.sh "$d"
for port in 8100 8101; do
 for i in {1..500}; do
  for p in 8100 8101; do kill -0 "$(cat "$d/$p.pid")"; done
  if curl -sf --max-time 3 "http://127.0.0.1:$port/health"; then break; fi
  sleep 3
 done
 curl -sf --max-time 5 "http://127.0.0.1:$port/health"
 if [ "$kind" = pd ]; then grep -q "BW_ALIGNMENT ${BW_UNIT:-${BW_PAGE:-528}} " "$d/$port.log"; fi
done
if [ "$kind" = pd ]; then
 setsid python -u scripts/deploy/conductor.py pd >"$d/router.log" 2>&1 </dev/null &
 echo $! >"$d/router.pid"
 url=http://127.0.0.1:8102
else
 url=http://127.0.0.1:8100
fi
python -u scripts/bench/verify_server.py --wait-timeout 50 --base-url "$url" --out "$d/verify.json" >"$d/verify.log" 2>&1
if [ "$kind" = dual ]; then
 python -u scripts/bench/verify_server.py --wait-timeout 50 --base-url http://127.0.0.1:8101 --out "$d/verify1.json" >"$d/verify1.log" 2>&1
fi
date
touch "$d/ready"
