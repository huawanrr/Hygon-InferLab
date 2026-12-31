from pathlib import Path
from collections import defaultdict
import asyncio
import time
import re
import os
import json

STAGES=("B1","B2","B3","B4","B5")

def confirm_allocations(events,n):
    if not events or not all(e["n"]==n for e in events):raise ValueError("wrong prompt extent")
    load=events[0]["external"]
    if not 0<=load<n:raise ValueError("bad transfer")
    if load:
        if len(events)!=2 or events[1]["external"]!=0 or events[1]["stamp"]<events[0]["stamp"]:
            raise ValueError("non-unique transfer or missing local resume")
    elif len(events)!=1:raise ValueError("duplicate local admission")
    return load

def schedule(trace):
    grouped=defaultdict(list)
    for e in trace["events"]:
        if e["event"]=="tool_wait":grouped[e["session_id"]].append((e["turn"],e["est_wait_s"]))
    visits={}
    for key,pairs in grouped.items():
        hot=0
        for turn,seconds in sorted(pairs):
            if (key,turn) in visits:continue
            cold=seconds>=20
            if not cold and not (turn>=3 and 2<=seconds<=5 and hot<2):continue
            if not cold:hot+=1
            info=dict(seed=turn,seconds=seconds,cold=cold)
            visits[key,turn]=dict(info,phase="save")
            visits[key,turn+1]=dict(info,phase="wake")
    return visits

def choose(stage,pair,first=False):
    if stage not in STAGES:raise ValueError(stage)
    policy=None
    if pair:
        if pair["phase"]=="save":policy="seed" if stage=="B1" else "save"
        elif pair["phase"]=="wake":policy="evict" if stage=="B1" else "restore"
        else:raise ValueError(pair)
        return ("first" if first else "delta"),policy
    return ("first" if first else "both" if stage in ("B1","B2") else "suffix",
            "active" if stage in ("B4","B5") else None)

def bank_for(out):
    d=Path(out).resolve().parent
    target=Path((d/"feedback").read_text().strip())
    if (target.resolve()!=target or target.parent!=Path("/dev/shm") or not re.fullmatch(r"bwhfb[.][a-zA-Z0-9]+",target.name)
        or target.stat().st_uid!=os.getuid() or target.stat().st_mode&0o077):raise ValueError("unsafe hint directory")
    return target

async def wait(out,key,turn,remaining,stamp,until):
    if not re.fullmatch("a[0-9a-f]{32}",stamp):raise ValueError("bad snapshot ID")
    if remaining<2:raise ValueError("unscaled test required")
    await asyncio.sleep(max(0,until-time.monotonic()-2))
    bank=bank_for(out)
    (bank/("hint-"+stamp)).touch(mode=0o600,exist_ok=False)
    with Path(out).with_suffix(".hints.jsonl").open("a") as f:
        print(json.dumps(dict(origin=stamp,key=key,turn=turn,issued=time.monotonic(),due=until)),file=f)

async def await_retirement(out,origins,timeout=40):
    if not origins:return
    if len(origins)!=len(set(origins)) or any(not re.fullmatch("a[0-9a-f]{32}",k) for k in origins):
        raise ValueError("non-unique snapshots")
    bank=bank_for(out)
    start=time.monotonic()
    pending=set(origins)
    while pending:
        pending={key for key in pending if any((bank/f"saved-{key}-{i}").exists() for i in range(4))}
        if not pending:break
        if time.monotonic()-start>=timeout:raise TimeoutError(("retirement did not finish",sorted(pending)))
        await asyncio.sleep(.25)
    await asyncio.sleep(.15)
    print("markers gone",len(origins),round(time.monotonic()-start,2),flush=True)
