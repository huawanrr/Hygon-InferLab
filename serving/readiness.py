import json
import os
from pathlib import Path

from vllm_patches.publication import publish


def attest(kind,rank,**data):
    if kind not in ("peers","store","mtp") or rank not in range(4) or os.environ["BW_ROLE"]!="consumer":
        raise ValueError("Invalid worker capability")
    row=dict(kind=kind,rank=rank,pid=os.getpid(),boot=os.environ["BW_INSTANCE"],**data)
    publish(Path(os.environ["BW_BRIDGE"])/f"ready-{rank}-{kind}.json",row)


def verify(bridge,boot,profile):
    kinds=["peers"]
    if profile!="core":kinds.append("store")
    if profile=="interactive":kinds.append("mtp")
    reports=[]
    workers=set()
    for rank in range(4):
        one={}
        for k in kinds:
            row=json.loads((bridge/f"ready-{rank}-{k}.json").read_bytes())
            if (row["boot"]!=boot or row["kind"]!=k or row["rank"]!=rank or
                    type(row["pid"]) is not int or row["pid"]<2):raise ValueError("Worker identity mismatch")
            one[k]=row
        pid=one["peers"]["pid"]
        if pid in workers or any(x["pid"]!=pid for x in one.values()):raise ValueError("Worker ownership mismatch")
        workers.add(pid)
        peers=one["peers"]
        if (peers["rows"],peers["checked"],peers["imports"])!=(40000896,384,3):raise ValueError("Incomplete PLE shard")
        if "store" in one:
            store=one["store"]
            if (store["mib"]!=2048 or store["node"]!=(2,2,5,5)[rank] or store["segments"]<1
                    or not store["async_lane"] or not store["verify"]):raise ValueError("Invalid Mooncake mount")
        if "mtp" in one and one["mtp"]["width"]!=2:raise ValueError("Expected MTP1")
        reports.append(one)
    return reports
