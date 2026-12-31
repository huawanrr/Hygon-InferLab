import asyncio
import sys
import os
import re
import socket
import time
import json
import uuid
from pathlib import Path
import aiohttp
from idle import bank_for
from verify_server import build_long_code_context
from trace_parts import events,index
from vllm_patches.publication import publish

async def main(folder,label):
    bank=bank_for(folder/label)
    bridge=Path((folder/"bridge").read_text().strip())
    if (bridge.resolve()!=bridge or bridge.parent!=Path("/dev/shm") or not re.fullmatch("bwhet[.][0-9a-zA-Z]+",bridge.name)
            or bridge.stat().st_uid!=os.getuid() or bridge.stat().st_mode&0o077):raise ValueError("unexpected trigger directory")
    tid="a"+uuid.uuid4().hex
    def payload():
        text=build_long_code_context(13500,"X-HGU-7082")+"\nWhich canary_header_value is in config/production_token.yaml? Reply only with its value."
        return dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=20,cache_salt=uuid.uuid4().hex,
            messages=[dict(role="user",content=text)],chat_template_kwargs={"enable_thinking":False})
    param=dict(do_remote_prefill=True,do_remote_decode=False,transfer_id=tid,bw_probe=True,bw_limit=0,
        bw_aligned=True,remote_engine_id="BWBridge",remote_bootstrap_addr="http://127.0.0.1:8998")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=160),connector=aiohttp.TCPConnector(force_close=True)) as client:
        async def ask(port,body,headers):
            async with client.post(f"http://127.0.0.1:{port}/v1/chat/completions",json=body,headers=headers) as res:
                raw=await res.read()
                if res.status!=200:return {"status":res.status,"message":raw.decode(errors="replace")[:155]}
                return {"status":res.status,"message":json.loads(raw)["choices"][0]["message"]["content"]}
        address=bank/tid
        begin=time.monotonic()
        try:
            with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as sock:
                sock.setblocking(False)
                sock.bind(str(address))
                problem=asyncio.create_task(ask(8101,dict(payload(),kv_transfer_params=param),{"X-Data-Parallel-Rank":"0"}))
                notice=json.loads(await asyncio.wait_for(asyncio.get_running_loop().sock_recv(sock,256),12))
                if notice[2]<=0:raise ValueError("no external reservation")
                publish(bridge/(tid+".cancel"),time.monotonic())
                bad=await problem
        finally:address.unlink(missing_ok=True)
        elapsed=time.monotonic()-begin
        recovered=await asyncio.gather(*(ask(8102,payload(),{"X-Session":f"heal-{tid}-{i}","X-Turn":"0"}) for i in range(4)))
        g,_=index(events(folder))
        probe=g[tid]
        result=dict(transfer=tid,notice=notice,status=bad,elapsed=elapsed,recovered=recovered,
            invalid=probe["load_invalid"],copies=probe["hetero"])
        with (folder/(label+".json")).open("x") as f:json.dump(result,f,indent=2)
        print(result,flush=True)
        if not probe["load_invalid"] or probe["hetero"] or (bridge/(tid+".cancel")).exists():
            raise ValueError("failure route unverified")
        if bad["status"]==200 and "X-HGU-7082" not in bad["message"]:raise ValueError("wrong recomputation")
        if any(x["status"]!=200 or "X-HGU-7082" not in x["message"] for x in recovered):
            raise ValueError("worker not healthy")
        print("isolated failure and 4 recoveries",flush=True)

if __name__=="__main__":asyncio.run(main(Path(sys.argv[1]),sys.argv[2]))
