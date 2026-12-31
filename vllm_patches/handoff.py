import time,json,os,socket,re

def eligible(local,n):
    return 0<local<n and n-local<=1024 and local*100>=85*n

def should_stay(local,n,limit):
    from control_plane.router_ppd import OnlinePPD
    return OnlinePPD.locally_serviceable(local,n,limit)

def announce(tid,local,n,external,stored=False,retry=False):
    if not re.fullmatch("[as][0-9a-fv][0-9a-f]{31}",tid):raise ValueError("invalid transfer ID")
    with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as sock:
        sock.settimeout(.05)
        message=[local,n,external]+(["first"] if retry else ["store"] if stored else [])
        dest=os.path.join(os.environ["BW_FEEDBACK"],tid)
        try:sock.sendto(json.dumps(message).encode(),dest)
        except OSError as exc:
            if os.path.exists(dest):
                from pathlib import Path
                from .publication import publish
                try:
                    publish(Path(dest+".notice"),message)
                    emit("probe_fallback",tid,errno=exc.errno)
                    return
                except OSError:pass
            emit("probe_abandoned",tid,errno=exc.errno)


def target(n,block):
    if n<2:return n
    return ((n-1)//block)*block or n-1

def aligned(params):
    return bool(params and params.get("bw_aligned"))

def emit(kind,tid,**data):
    print("BW_TRACE",json.dumps(dict(kind=kind,tid=tid,stamp=time.monotonic(),**data),separators=(",",":")),flush=True)

def truncate(request,n):
    if request.prompt_token_ids is None or not 0<n<request.num_prompt_tokens:
        raise ValueError("unsupported prompt")
    del request.prompt_token_ids[n:]
    del request._all_token_ids[n:]
    request.num_prompt_tokens=n
    request.max_tokens=1
    request.kv_transfer_params["_p_side_truncated"]=True

class TrackedList(list):
    pass

def track_batches(worker,ipc=None):
    build=worker._build_transfer_params
    async def tracked(ready_reqs,agent_meta,local_regions,remote_regions):
        result=await build(ready_reqs,agent_meta,local_regions,remote_regions)
        src=TrackedList(result[0])
        src.ids=[m.transfer_id for rid,m in ready_reqs if rid not in result[3]]
        if src and src.ids and ipc and ipc.async_enabled and all(k.startswith("a") for k in src.ids):
            import asyncio
            remote=f"{agent_meta.remote_hostname}:{agent_meta.remote_port}"
            event,ticket=await worker.sender_loop.run_in_executor(worker._sender_executor,ipc.stage,remote,src,result[1],result[2])
            while not event.query():await asyncio.sleep(.00025)
            src.ticket=ticket
        return (src,*result[1:])
    worker._build_transfer_params=tracked
