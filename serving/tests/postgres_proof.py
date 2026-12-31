import argparse
import asyncio
import contextlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import time

from aiohttp.test_utils import TestClient,TestServer
from .fake import pair,BODY
from serving.gateway import Gateway,CHAT
from serving.postgres import PostgresLedger

KEY="BW_TEST_PRIVATE_DATABASE"

def pg_tool(root,tool):
    p=root/(tool+".exe" if os.name=="nt" else tool)
    if not p.is_file():raise FileNotFoundError(p)
    return str(p)

def unused_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        return s.getsockname()[1]

@contextlib.contextmanager
def database(binaries,tmp):
    secret=secrets.token_hex(32)
    port=unused_port()
    data=tmp/"cluster"
    init=pg_tool(binaries,"initdb")
    ctl=pg_tool(binaries,"pg_ctl")
    opts=dict(check=True,stdout=subprocess.DEVNULL,stdin=subprocess.DEVNULL,timeout=40)
    if os.name=="nt":opts["creationflags"]=subprocess.CREATE_NO_WINDOW
    pwfile=tmp/"pg-init"
    with os.fdopen(os.open(pwfile,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w") as out:print(secret,file=out)
    subprocess.run([init,"-U","bw","-D",str(data),"--encoding=UTF8","--locale=C","--auth=scram-sha-256",
        "--pwfile="+str(pwfile)],**opts)
    pwfile.unlink()
    env=os.environ.get(KEY)
    os.environ[KEY]=f"host=127.0.0.1 port={port} dbname=postgres user=bw password={secret}"
    running=False
    def server(start):
        nonlocal running
        if start==running:return
        args=["start","-l",str(tmp/"postgres.log"),"-o",f"-p {port} -h 127.0.0.1"] if start else ["stop","-m","fast"]
        try:subprocess.run([ctl,"-D",str(data),"-w","-t","25",*args],**opts)
        finally:running=(data/"postmaster.pid").exists()
        if running!=start:raise RuntimeError("Unexpected test database state")
    try:
        server(True)
        yield server
    finally:
        server(False)
        if env is None:os.environ.pop(KEY,None)
        else:os.environ[KEY]=env

async def check(tmp,server):
    async with pair() as (v,p),contextlib.AsyncExitStack() as scope:
        config=tmp/"pools.json"
        config.write_text(json.dumps([p]))
        clients=[]
        stores=[]
        for _ in range(2):
            db=PostgresLedger(KEY,lease=1.2)
            stores.append(db)
            scope.callback(db.close)
            g=Gateway(config,db,interval=120.,read_timeout=6.)
            c=await scope.enter_async_context(TestClient(TestServer(g.application())))
            clients.append(c)
        a,b=clients
        assert a.server.port!=b.server.port
        first={"X-Session":"session-a"}
        v.flag="block"
        task=asyncio.create_task(a.post(CHAT,json=BODY,headers=first))
        await asyncio.wait_for(v.entered.wait(),4)
        try:
            conflict=await b.post(CHAT,json=BODY,headers=first)
            cold=await b.post(CHAT,json=BODY)
            assert conflict.status==409 and cold.status==429
            assert len(v.issues)==1 and not v.requests
        finally:v.release.set()
        assert (await task).status==200
        v.flag="normal"
        follow=await b.post(CHAT,json=BODY,headers=first)
        assert follow.status==200 and follow.headers["X-BW-Class"]=="warm"
        assert v.rank[0]==v.rank[1]
        state=await (await a.get("/state")).json()
        assert state["sessions"]==1 and state["counters"]["completed"]==2
        await asyncio.to_thread(server,False)
        unavailable=await a.get("/health")
        assert unavailable.status==503
        off=await b.post(CHAT,json=BODY)
        assert off.status==503 and len(v.requests)==2
        await asyncio.to_thread(server,True)
        end=time.monotonic()+12
        while time.monotonic()<end:
            status=await b.get("/state")
            if status.status==200:break
            await asyncio.sleep(.2)
        assert status.status==200 and (await status.json())["sessions"]==1
        assert stores[0].status()["counters"]==stores[1].status()["counters"]
        return dict(gateways=2,conflict=conflict.status,cold=cold.status,follow=follow.headers["X-BW-Class"],
                    same_rank=True,generated=len(v.requests),db_off_health=unavailable.status,
                    db_off_chat=off.status,sessions_after_restart=1,counters=state["counters"])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--bin",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--scratch",type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch,prefix="agent-pg-") as td:
        tmp=Path(td)
        with database(args.bin.resolve(),tmp) as server:
            rows=asyncio.run(check(tmp,server))
    print("PG_PROOF",json.dumps(rows))
    if args.out:
        with args.out.open("x") as f:json.dump(rows,f,indent=2)

if __name__=="__main__":main()
