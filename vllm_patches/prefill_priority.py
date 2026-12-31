from functools import wraps
from hashlib import sha256
from pathlib import Path
import inspect
import os
from .handoff import emit

class Interleave:
    def __init__(self,tail=0):
        if type(tail) is not int or tail not in (0,528):raise ValueError("unexpected P checkpoint width")
        self.history={}
        self.tail=tail

    def decide(self,s,r,width):
        p=r.kv_transfer_params or {}
        if not p.get("bw_yield") or r.priority<0 or not width or r.num_computed_tokens>=r.num_prompt_tokens:return None
        if not r.num_computed_tokens or r not in s.running:return None
        step=s.current_step
        live={q.request_id for q in s.running}
        self.history={key:v for key,v in self.history.items() if key in live}
        tick,serial,done,target,position=self.history.get(r.request_id,(-1,0,-1,None,-1))
        if r.num_computed_tokens!=done:serial=0
        if tick==step or serial>=2+bool(self.tail):return None
        def waiting(x):
            return x.priority<r.priority and (x.kv_transfer_params or {}).get("bw_yield") and x.num_computed_tokens<x.num_prompt_tokens
        high=next((q for q in s.running[s.running.index(r)+1:] if waiting(q)),None)
        if serial==2:
            if high is None or target!=high.request_id or high.num_computed_tokens<=position:return None
            params=high.kv_transfer_params
            if (not params.get("bw_whole") or not params.get("bw_active") or
                not 0<high.num_prompt_tokens-high.num_computed_tokens<=self.tail):return None
        if high is None and s.waiting and len(s.running)+s.num_waiting_for_streaming_input<s.max_num_running_reqs:
            for top in s.waiting:
                if waiting(top) and not s._is_blocked_waiting_status(top.status):
                    high=top
                    break
        if high is None:return None
        if not serial:target=high.request_id
        if target!=high.request_id:target=None
        self.history[r.request_id]=(step,serial+1,r.num_computed_tokens,target,high.num_computed_tokens)
        return dict(step=step,consecutive=serial+1,used=r.num_computed_tokens,prompt=r.num_prompt_tokens,width=width,
                    ahead=high.kv_transfer_params["transfer_id"],active=len(s.running),priority=high.priority,
                    remaining=high.num_prompt_tokens-high.num_computed_tokens)

def cold_cap(request,width,block):
    p=request.kv_transfer_params or {}
    limit=p.get("bw_chunk")
    if (not p.get("bw_yield") or request.priority<0 or not p.get("bw_whole") or
        type(limit) is not int or limit<block or limit%block):return width
    return min(width,limit)

def terminal_width(request,width,block,local,external):
    if external or width<=1 or request.num_tokens!=request.num_prompt_tokens:return width
    start=request.num_computed_tokens+local
    tail=request.num_prompt_tokens//block*block
    return tail-start if start<tail<start+width else width

def qos_enabled(connector):
    return connector.producer and os.getenv("BW_QOS")=="1"

def can_yield(request,block):
    return (request.kv_transfer_params or {}).get("bw_yield") and request.num_prompt_tokens-request.num_computed_tokens>=block

def install(connector,terminal=False):
    from vllm.v1.core.sched.scheduler import Scheduler
    signature=sha256(Path(inspect.getfile(Scheduler)).read_bytes()).hexdigest()
    if signature!="2573c51b6349314fba0b3a8cf15c942bc1b55ed550cdaa0f77ca6102a8d840be":raise ValueError("unexpected scheduler")
    prior=Scheduler._mamba_block_aligned_split
    if hasattr(prior,"bw_interleave"):raise RuntimeError("duplicate priority")
    qos=qos_enabled(connector)
    tail=qos and not terminal and os.getenv("BW_TAIL_YIELD")=="1" and os.getenv("BW_HET_PROFILE")=="core"
    policy=Interleave(connector.physical if tail else 0)
    @wraps(prior)
    def split(s,request,num_new_tokens,num_new_local_computed_tokens=0,num_external_computed_tokens=0):
        if s.connector is connector and qos:
            from .boundary import cap
            num_new_tokens=cap(request,num_new_tokens,num_new_local_computed_tokens,num_external_computed_tokens)
            if (request.kv_transfer_params or {}).get("bw_chunk"):
                num_new_tokens=cold_cap(request,num_new_tokens,connector.physical)
        width=prior(s,request,num_new_tokens,num_new_local_computed_tokens,num_external_computed_tokens)
        if s.connector is connector and terminal:
            width=terminal_width(request,width,connector.physical,num_new_local_computed_tokens,num_external_computed_tokens)
        if s.connector is connector and qos and can_yield(request,connector.physical):
            decision=policy.decide(s,request,width)
            if decision is not None:
                emit("P_yield",request.kv_transfer_params["transfer_id"],**decision)
                return 0
        return width
    split.bw_interleave=True
    Scheduler._mamba_block_aligned_split=split
    if qos:print("BW_PREFILL_INTERLEAVE",signature,flush=True)
    if terminal:print("BW_PREFILL_ALIGN",connector.physical,flush=True)
