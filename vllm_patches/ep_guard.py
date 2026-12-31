from functools import wraps
from time import perf_counter_ns
from weakref import ref

_checks=[]
_installed=None

def require_hook():
    import sys
    if _installed is None or sys.modules.get("vllm.distributed.eplb.eplb_state") is not _installed:
        raise RuntimeError("EPLB hook not installed")
    return getattr(_installed._move_to_workspace,"_bw_pinned",False)

def watch(callback):
    _checks.append(callback)

def refresh():
    return [check() for check in tuple(_checks)]

def pinned_eplb(module):
    from hashlib import sha256
    from pathlib import Path
    name="vllm.distributed.eplb.eplb_state"
    if getattr(module,"__name__",None)!=name:return False
    path=getattr(module,"__file__",None)
    if not path:return False
    for fn in (module._move_to_workspace,getattr(module,"_commit_eplb_maps_for_layer",None),module.EplbState.rearrange):
        if getattr(fn,"__module__",None)!=name or getattr(getattr(fn,"__code__",None),"co_filename",None)!=path:
            return False
    return sha256(Path(path).read_bytes()).hexdigest()=="74a18b7c7261912bfd4b2a5017e13beabf475efc2603d086bcebc7052744656b"

def check_pending(state,step,layers):
    src=state.pending_result.new_physical_to_logical_map
    layout=tuple(state.physical_to_logical_map.shape)
    logical=tuple(state.logical_to_physical_map.shape)
    if (len(layout)!=2 or layout[0]!=layers or len(logical)!=3 or logical[0]!=layers
        or not 0<=step<layers or not 0<logical[1]<=layout[1] or logical[2]<1):
        raise ValueError("invalid EPLB destination layout")
    if src.device.type!="cpu" or tuple(src.shape)!=(layout[1],):
        raise ValueError("expected a host-side EPLB row")
    row=src.numpy()
    if row.dtype.kind not in "iu":raise ValueError("invalid EPLB index dtype")
    counts=[0]*logical[1]
    for expert in row.tolist():
        if not 0<=expert<len(counts):raise ValueError("out-of-range logical expert")
        counts[expert]+=1
    if min(counts)<1 or max(counts)>logical[2]:raise ValueError("incomplete or oversized replica set")

def install(module):
    global _installed
    if _installed is module:return
    if _installed is not None:raise RuntimeError("conflicting EPLB module")
    pinned=pinned_eplb(module)
    cls=module.EplbState
    rearrange,update,move=cls.rearrange,cls.update_mapping,module._move_to_workspace
    @wraps(update)
    def immediate(*args,**kwargs):
        result=update(*args,**kwargs)
        refresh()
        return result
    @wraps(rearrange)
    def schedule(self,*args,**kwargs):
        result=rearrange(self,*args,**kwargs)
        profiling=args[0] if args else kwargs.get("is_profile",False)
        if (not pinned or getattr(self,"is_async",False) is not True or profiling
            or not getattr(self,"model_states",None) or not all(getattr(m,"rebalanced",False) is True for m in self.model_states.values())):
            refresh()
        return result
    @wraps(move)
    def commit(model_state,ep_rank):
        step=getattr(getattr(model_state,"pending_result",None),"layer_idx",None)
        total=getattr(getattr(model_state,"model",None),"num_moe_layers",None)
        ready=(pinned and getattr(model_state,"rebalanced",False) is True and type(step) is int
            and type(total) is int and 0<=step<total and getattr(model_state,"_bw_next",0)==step)
        if pinned and type(step) is int and type(total) is int and 0<=step<total:
            start=perf_counter_ns()
            check_pending(model_state,step,total)
            elapsed=perf_counter_ns()-start
            model_state._bw_cpu_rows=(model_state._bw_cpu_rows if ready and step else 0)+1
            model_state._bw_cpu_ns=(model_state._bw_cpu_ns if ready and step else 0)+elapsed
        result=move(model_state,ep_rank)
        if ready and step+1<total and model_state.rebalanced is True:
            model_state._bw_next=step+1
            return result
        if pinned:model_state._bw_next=0
        start=perf_counter_ns()
        sizes=refresh()
        elapsed=perf_counter_ns()-start
        if pinned:
            from .handoff import emit
            final=ready and step+1==total and model_state.rebalanced is False
            emit("ep_guard_commit" if final else "ep_guard_fallback",[],rank=ep_rank,layers=total,
                deferred=step if final else 0,refreshes=len(sizes),watchers=len(_checks),refresh_ns=elapsed,
                cpu_rows=getattr(model_state,"_bw_cpu_rows",0),cpu_ns=getattr(model_state,"_bw_cpu_ns",0),
                gpu_rows=[v for v in sizes if type(v) is int and v>0])
        return result
    cls.rearrange=schedule
    cls.update_mapping=immediate
    commit._bw_pinned=pinned
    module._move_to_workspace=commit
    _installed=module

def check_width(total,width,actual):
    if width!=total or actual!=total:raise ValueError(("EP4 plan and expert slots differ",total,width,actual))

def balanced(values,total):
    return (len(values)==total and all(v>=-1 for v in values)
        and sorted(v for v in values if v>=0)==list(range(total//4)))

class PhysicalMaps:
    def __init__(self,total):
        self.total=total
        self.seen={}
        self.frozen={}

    def key(self,t):
        return (t.data_ptr(),None if t.is_inference() else t._version)

    def check(self,t,capturing):
        return self.resolve(t,capturing,False) is not None

    def resolve(self,t,capturing,freeze):
        slot=id(t)
        cached=self.seen.get(slot)
        if cached is not None and cached[0]() is t and bool(cached[2])==freeze:
            if cached[1]==self.key(t):return self.frozen[cached[2]] if freeze else t
            if freeze:raise ValueError("static EP4 map identity changed")
        self.seen.pop(slot,None)
        if capturing:return None
        source=t.detach().clone() if freeze else t.detach()
        values=source.cpu().tolist()
        if not balanced(values,self.total):raise ValueError("invalid EP4 local slot layout")
        layout=(t.device,t.dtype,tuple(values)) if freeze else None
        if freeze and layout not in self.frozen:
            self.frozen[layout]=source
            if t.is_cuda:
                from .handoff import emit
                from vllm.distributed.parallel_state import get_ep_group
                emit("ep_slot_snapshot",[],rank=get_ep_group().rank_in_group,slots=len(values),
                    local=sum(x>=0 for x in values),separate=t.data_ptr()!=source.data_ptr())
        self.seen[slot]=(ref(t),self.key(t),layout)
        return self.frozen[layout] if freeze else t

    def validate(self):
        import torch
        tracked=[(t,layout) for old,_,layout in self.seen.values() if (t:=old()) is not None]
        self.seen.clear()
        if not tracked:return 0
        live=[t for t,_ in tracked]
        if live[0].is_cuda and torch.cuda.is_current_stream_capturing():raise RuntimeError("EPLB refresh during capture")
        rows=torch.stack([t.detach() for t in live]).cpu().tolist()
        if not all(balanced(x,self.total) and (layout is None or tuple(x)==layout[2]) for x,(_,layout) in zip(rows,tracked,strict=True)):
            raise ValueError("invalid EP4 local slots after redistribution")
        self.seen={id(t):(ref(t),self.key(t),layout) for t,layout in tracked}
        return len(rows) if live[0].is_cuda else 0
