import argparse
import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from aiohttp import ClientSession,ClientError,ClientTimeout,TCPConnector
from serving.gateway import CHAT
from .fake import BODY,pair
from .postgres_proof import unused_port


def worker(supervisor,pid,output):
    if pid<=1 or pid==supervisor:raise RuntimeError("Invalid worker id")
    child=Path("/proc")/str(pid)
    fields=dict(line.split(":",1) for line in (child/"status").read_text().splitlines() if ":" in line)
    if (int(fields["PPid"])!=supervisor or not (child/"fd/1").samefile(output)
        or b"spawn_main" not in (child/"cmdline").read_bytes()):
        raise RuntimeError("Wrong parent, log or command")
    return child

async def ready(client,origin,exclude=()):
    end=time.monotonic()+18
    while time.monotonic()<end:
        try:
            async with client.get(origin+"/state") as r:
                if r.status==200:
                    data=await r.json()
                    if data["ready"] and data["pid"] not in exclude:return data
        except (ClientError,TimeoutError,OSError):pass
        await asyncio.sleep(.08)
    raise TimeoutError("No eligible gateway worker")

def population(log):
    starts=set()
    dead=set()
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("worker_start "):starts.add(int(line.split()[1]))
        elif line.startswith("worker_exit "):dead.add(int(line.split()[1]))
    return starts-dead

async def check(tmp):
    async with pair() as (node,p):
        cfg=tmp/"pools.json"
        cfg.write_text(json.dumps([p]))
        state=tmp/"ledger.db"
        log=tmp/"service.log"
        port=unused_port()
        origin=f"http://127.0.0.1:{port}"
        with log.open("xb") as f:
            process=subprocess.Popen([sys.executable,"-Bu","-m","serving","--config",str(cfg),
                "--state",str(state),"--port",str(port),"--workers","2","--lease","1.5"],
                stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            async with ClientSession(timeout=ClientTimeout(total=5)) as client,ClientSession(
                    connector=TCPConnector(force_close=True),timeout=ClientTimeout(total=5)) as other:
                current=await ready(client,origin)
                pid=current["pid"]
                second=(await ready(other,origin,(pid,)))["pid"]
                assert {pid,second}==population(log)
                first={"X-Session":"good"}
                abort={"X-Session":"lost"}
                async with client.post(origin+CHAT,json=BODY,headers=first) as r:
                    assert r.status==200
                    await r.read()
                assert (await ready(client,origin))["pid"]==pid
                node.flag="block"
                task=asyncio.create_task(client.post(origin+CHAT,json=BODY,headers=abort))
                await asyncio.wait_for(node.entered.wait(),3.)
                worker(process.pid,pid,log)
                os.kill(pid,signal.SIGKILL)
                pending=await other.post(origin+CHAT,json=BODY,headers=abort)
                assert pending.status==409
                with suppress(ClientError,ConnectionError):await task
                assert task.done() and task.exception() is not None
                node.flag="normal"
                node.release.set()
                async with other.post(origin+CHAT,json=BODY,headers=first) as r:
                    assert r.status==200 and r.headers["X-BW-Class"]=="warm"
                    await r.read()
                after=await ready(other,origin,(pid,second))
                assert pid not in population(log) and second in population(log)
                worker(process.pid,after["pid"],log)
                end=time.monotonic()+6
                while time.monotonic()<end:
                    state=await ready(other,origin)
                    if not state["pools"]["a"]["active"]:break
                    await asyncio.sleep(.1)
                assert state["pools"]["a"]["active"]==0
                async with other.post(origin+CHAT,json=BODY,headers=abort) as r:
                    assert r.status==200 and r.headers["X-BW-Class"]=="cold"
                    await r.read()
                final=await ready(other,origin)
                assert final["counters"]["expired"]==1 and final["counters"]["completed"]==3
                assert len(node.requests)==3 and len(node.issues)==4
                return dict(original=[pid,second],replacement=after["pid"],ready=sorted(population(log)),
                    immediate_conflict=409,prior_session="warm",orphan="expired",resubmitted="cold",
                    no_generation_retry=True,counters=final["counters"],sessions=final["sessions"])
        finally:
            if process.poll() is None:process.terminate()
            await asyncio.to_thread(process.wait,20)
            if process.returncode!=0:
                print(log.read_text(errors="replace")[-1450:])
                raise RuntimeError(("Supervisor failure",process.returncode))
            for pid in population(log):
                child=Path("/proc")/str(pid)
                if child.exists() and (child/"fd/1").exists() and (child/"fd/1").samefile(log):
                    raise RuntimeError("Worker leaked")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="bw-process-") as d:
        result=asyncio.run(check(Path(d)))
    print("WORKER_PROOF",json.dumps(result))
    if args.out:
        with args.out.open("x") as f:json.dump(result,f,indent=2)

if __name__=="__main__":main()
