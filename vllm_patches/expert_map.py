from functools import wraps
from hashlib import sha256
import weakref
from collections import Counter
from .handoff import emit

_states=[]

def install(module):
    if getattr(module,"_bw_registered",False):return
    cls=module.EplbState
    init=cls.__init__
    @wraps(init)
    def capture(self,*args,**kwargs):
        init(self,*args,**kwargs)
        _states.append(weakref.ref(self))
    cls.__init__=capture
    from .ep_guard import install as protect
    protect(module)
    module._bw_registered=True

def summarize(rows):
    if not rows:raise ValueError("missing expert map")
    slots=len(rows[0])
    if slots%4 or any(len(r)!=slots or set(r)!=set(range(256)) for r in rows):raise ValueError("invalid physical expert map")
    local=slots//4
    initial=[i%256 for i in range(slots)]
    def moved(row):
        return sum(sum((Counter(row[i:i+local])-Counter(initial[i:i+local])).values()) for i in range(0,slots,local))
    migration=[moved(row) for row in rows]
    signatures=[sha256(bytes(r)).hexdigest() for r in rows]
    return dict(layers=len(rows),slots=slots,redundant=slots-256,sha=sha256("".join(signatures).encode()).hexdigest(),
        changed=sum(initial[i]!=x for layer in rows for i,x in enumerate(layer)),
        relocated=sum(migration),redistributed=sum(bool(n) for n in migration))

def sample(tid,rank):
    try:
        details=[]
        for ref in _states:
            state=ref()
            if state is None:continue
            for item in state.model_states.values():
                rows=item.physical_to_logical_map.detach().cpu().tolist()
                details.append(dict(step=state.expert_rearrangement_step,pending=bool(item.rebalanced),**summarize(rows)))
        emit("expert_map",tid,rank=rank,details=details)
    except Exception as exc:
        emit("map_failed",tid,rank=rank,error=type(exc).__name__,detail=str(exc)[:150])
