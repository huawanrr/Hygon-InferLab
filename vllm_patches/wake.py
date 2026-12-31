import asyncio
import time
from pathlib import Path

def suffix_tokens(history,prior,tokenizer):
    if not tokenizer or not prior:return None
    boundary,stamp,tail=prior
    if history.single and tail and history.single[0]==tail[0]:
        text=history.single[1]
        addition=text[max(0,tail[1]+256):]
    else:
        addition=history.prefix[boundary:]
    if not addition:return None
    return len(tokenizer.encode(addition,add_special_tokens=False).ids)

def ordinary_limit(p):
    ceiling=p["bw_wake_limit"]
    limit=p.get("bw_limit",0)
    if type(limit) is not int or limit<1:return 0
    return min(limit,ceiling)

def choose(p,n,local):
    if not (type(n) is int and type(local) is int and n>local>=0):raise ValueError("invalid physical extent")
    ceiling=p["bw_wake_limit"]
    if type(ceiling) is not int or not 0<ceiling<=1024:raise ValueError("unsafe wake limit")
    tier=p.get("bw_tier")
    if tier in ("restore","resident"):
        if local and n-local<=ceiling:return "local",local
        k=p.get("bw_restore_size",0)
        if not local and p.get("bw_origin") and 0<k<n and n-k<=ceiling and k<=p["bw_cut"]:
            return "store",k
        return "first",max(local,p.get("bw_candidate",0),k if p.get("bw_origin") else 0)
    from control_plane.router_ppd import OnlinePPD
    limit=ordinary_limit(p)
    if OnlinePPD.locally_serviceable(local,n,limit):return "local",local
    return "first",local

def redo(options):
    keep={"bw_active","bw_sid","bw_trial"}
    return dict(bw_aligned=False,bw_reentered=True,**{k:v for k,v in options.items() if k in keep})

async def close_probe(pending,address,timeout=10.):
    if not pending.done():pending.cancel()
    r,=await asyncio.gather(pending,return_exceptions=True)
    if not isinstance(r,BaseException):r.close()
    marker=Path(address+".closed")
    until=time.monotonic()+timeout
    while not marker.exists():
        if time.monotonic()>=until:raise TimeoutError("D did not retire rejected prefix probe")
        await asyncio.sleep(.004)
    if marker.read_text()!="0":raise ValueError("rejected probe did work")
    marker.unlink(missing_ok=True)
