import subprocess
import socket
import time
import os
import signal
import sys
from pathlib import Path

exe="/tmp/bwmoon/mooncake/mooncake_master"
args=[exe,"--rpc_address=127.0.0.1","--rpc_port=19089","--enable_http_metadata_server=true",
    "--http_metadata_server_host=127.0.0.1","--http_metadata_server_port=19088","--metrics_host=127.0.0.1","--metrics_port=19087"]

def up(port):
    with socket.socket() as s:
        s.settimeout(.5)
        return s.connect_ex(("127.0.0.1",port))==0

def main(d,mode):
    dest=d/"master.log"
    file=d/"master.pid"
    if mode=="start":
        if any(up(p) for p in (19087,19088,19089)):raise RuntimeError("Store ports are busy")
        d.mkdir()
        with dest.open("xb") as output:
            proc=subprocess.Popen(args,start_new_session=True,stdin=subprocess.DEVNULL,stdout=output,stderr=output)
        file.write_text(str(proc.pid))
        for _ in range(40):
            time.sleep(.5)
            if proc.poll() is not None:raise RuntimeError("Store startup failed")
            if all(up(p) for p in (19088,19089)):return
        raise TimeoutError("Store readiness")
    if mode!="stop":raise ValueError(mode)
    pid=int(file.read_text())
    folder=Path("/proc")/str(pid)
    if not folder.exists():return
    if not (folder/"fd/1").samefile(dest) or (folder/"cmdline").read_bytes().split(b"\0")[:-1]!=[s.encode() for s in args]:
        raise RuntimeError("Wrong master process")
    os.kill(pid,signal.SIGTERM)
    for _ in range(40):
        time.sleep(.5)
        if not any(up(p) for p in (19087,19088,19089)):return
    raise TimeoutError("Store still running")

if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])
