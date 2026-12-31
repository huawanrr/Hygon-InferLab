import asyncio
from pathlib import Path
import sys
import json
import aiohttp
from cross_probe import capture
from decode_probe import group,valid_tokens
from device_trace import known,analyze,devices

def validate(warm,trial,c):
    for s in (warm,trial):
        if (not 1<=c<=64 or s["n"]!=c or len(s["rows"])!=c or
                [x["i"] for x in s["rows"]]!=list(range(c)) or
                not all(valid_tokens(x["ids"]) for x in s["rows"])):raise ValueError("incomplete EP decode")
    if any(a["ids"][:4]!=b["ids"][:4] for a,b in zip(warm["rows"],trial["rows"])):raise ValueError("profile changed the start of the answer")

async def profile(root,c):
    d=root/("ep_profile_"+str(c))
    if not 1<=c<=64:raise ValueError(c)
    d.mkdir()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600),read_bufsize=4<<20) as client:
        warm=await group(client,"http://127.0.0.1:8101",c,4)
        (d/"warmup.json").write_text(json.dumps(warm,allow_nan=False))
        before=known(root)
        await capture(client,True)
        try:
            trial=await group(client,"http://127.0.0.1:8101",c,4)
        finally:
            await capture(client,False)
    (d/"probe.json").write_text(json.dumps(trial,allow_nan=False))
    validate(warm,trial,c)
    analyze(root,d,before)
    data=devices(d/"device.json")
    count=[r["hits"].get("EP4_assign",0) for r in data]
    print("EP_KERNEL_HITS",c,count,flush=True)
    (d/"done").touch()

if __name__=="__main__":asyncio.run(profile(Path(sys.argv[1]),int(sys.argv[2])))
