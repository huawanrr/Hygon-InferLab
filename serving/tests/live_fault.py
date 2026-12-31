import argparse
import asyncio
import json
from pathlib import Path
import tempfile
import uuid

from aiohttp import ClientSession,ClientTimeout
from aiohttp.test_utils import TestClient,TestServer
from serving.engine import directory,owned
from serving.gateway import Gateway,CHAT
from serving.ledger import Ledger
from serving.smoke import request,GW
from .trace_reader import traces

class FaultGateway(Gateway):
    def __init__(self,cfg,db):
        super().__init__(cfg,db,interval=30.,read_timeout=60.)
        self.variant=""
        self.entered=asyncio.Event()
        self.unblock=asyncio.Event()
        self.pending=[]
        self.canceled={}
        self.d_requests=0

    async def json_from(self,p,url,body,headers=None):
        reply=await super().json_from(p,url,body,headers)
        if url==p.p+"/v1/completions":
            self.pending.append(body["kv_transfer_params"]["transfer_id"])
            if self.variant=="disconnect":
                self.entered.set()
                await self.unblock.wait()
        return reply

    async def post(self,p,url,body,headers=None):
        if url==p.d+CHAT:
            self.d_requests+=1
            if self.variant not in ("invalid","schema"):raise AssertionError("Unexpected decode")
            body=dict(body,temperature=-1. if self.variant=="invalid" else "not-a-number")
        return await super().post(p,url,body,headers)

    async def cancel_offer(self,p,tid):
        result=await super().cancel_offer(p,tid)
        self.canceled[tid]=result
        return result

class ExpiredReservation(Ledger):
    def decoded(self,h):return False

async def run(d):
    if not all(owned(d,port) for port in (8100,8101,8102)):raise RuntimeError("Unexpected service ownership")
    if not (d/"ready").exists():raise RuntimeError("No ready file")
    out=[]
    async with ClientSession(timeout=ClientTimeout(total=6)) as client:
        async with client.get(GW+"/state") as r:
            v=await r.json()
            assert r.status==200 and v["ready"] and not any(e["active"] for e in v["pools"].values())
    bridge=Path((d/"bridge").read_text())
    with tempfile.TemporaryDirectory(prefix="fault-check-") as root:
        for label in ("schema","invalid","lost","disconnect"):
            store=ExpiredReservation if label=="lost" else Ledger
            g=FaultGateway(d/"pools.json",store(Path(root)/(label+".db")))
            g.variant=label
            async with TestClient(TestServer(g.application(),handler_cancellation=True)) as c:
                payload=dict(request("plain"),cache_salt=uuid.uuid4().hex)
                if label=="disconnect":
                    task=asyncio.create_task(c.post(CHAT,json=payload))
                    await asyncio.wait_for(g.entered.wait(),35)
                    task.cancel()
                    await asyncio.gather(task,return_exceptions=True)
                    assert task.cancelled()
                    status="client_disconnected"
                else:
                    async with c.post(CHAT,json=payload) as response:
                        status=response.status
                        info=await response.json()
                        if status!=(400 if label in ("schema","invalid") else 503):
                            raise RuntimeError((status,str(info)[:230]))
                try:
                    tid,=g.pending
                    for _ in range(120):
                        group=traces(d)[tid]
                        state=await g.status()
                        if (tid in g.canceled and group["release"] and not any(e["active"] for e in state["pools"].values())
                            and not any(bridge.glob(tid+"*"))):break
                        await asyncio.sleep(.05)
                    cancel=g.canceled[tid]
                    if group["D_in"]:
                        rejected,=group["agent_recompute"]
                        assert label=="invalid" and rejected["state"]=="cancelled"
                        assert group["D_in"][0]["cut"]==0 and group["D_out"][0]["computed"]==0
                        assert cancel in ("cancelled","gone")
                        owner="D_reject"
                    else:
                        assert cancel=="cancelled"
                        owner="gateway"
                    assert not any(bridge.glob(tid+"*")) and not group["agent_import"] and not group["hetero"]
                    assert g.d_requests==int(label in ("schema","invalid")) and state["ready"] and not any(e["active"] for e in state["pools"].values())
                    created,=group["P_out"]
                    released,=group["release"]
                    delta=released["stamp"]-created["stamp"]
                    assert created["published"] and not released["expired"] and 0<=delta<6.
                    out.append(dict(variant=label,status=status,tid=tid,elapsed=delta,expired=False,ack=True,owner=owner,control=cancel,
                                    d_imports=0,d_http=g.d_requests,pending_files=0,active=0))
                    print("fault",label,status,delta,flush=True)
                finally:g.unblock.set()
    return out

def main():
    if not __debug__:raise RuntimeError("Enable Python assertions")
    p=argparse.ArgumentParser()
    p.add_argument("tag")
    args=p.parse_args()
    d=directory(args.tag)
    dest=d/"abort.json"
    if dest.exists():raise FileExistsError(dest)
    rows=asyncio.run(run(d))
    with dest.open("x") as out:json.dump(rows,out,indent=1)

if __name__=="__main__":main()
