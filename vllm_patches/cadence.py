import inspect
import time
from hashlib import sha256
from pathlib import Path
from .handoff import emit

class Cadence:
    def __init__(self,limit=.62):
        if not .05<=limit<=1:raise ValueError(limit)
        self.limit=limit
        self.free=100
        self.last=None
        self.sequence=0
        self.wait={}
        self.released=[]
        self.reasons={}

    def start(self,now,active,finished):
        self.sequence+=1
        self.active=active
        self.now=now
        self.open=None
        self.released=[]
        self.reasons={}
        self.wait={k:v for k,v in self.wait.items() if k in finished}

    def acquire(self,rid,tid,period):
        if type(period)!=int or period<1 or period>40:raise ValueError(period)
        if self.open is None:
            if self.active==0:self.open="idle"
            elif self.last is None or self.free>=period:self.open="steps"
            elif self.now-self.last>=self.limit:self.open="time"
            else:self.open=False
        if not self.open:
            self.wait.setdefault(rid,self.now)
            return False
        self.released.append(tid)
        self.reasons[tid]=dict(period=period,delay=self.now-self.wait.pop(rid,self.now))
        return True

    def advance(self,tokens,prefills):
        if prefills:
            self.last=self.now
            self.free=0
        elif tokens>0:self.free+=1

def install(connector):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus
    signature=sha256(Path(inspect.getfile(Scheduler)).read_bytes()).hexdigest()
    if signature!="2573c51b6349314fba0b3a8cf15c942bc1b55ed550cdaa0f77ca6102a8d840be":raise ValueError("unexpected scheduler")
    original=Scheduler.schedule
    promote=Scheduler._try_promote_blocked_waiting_request
    if hasattr(original,"bw_cadence"):raise RuntimeError("duplicate cadence")
    controller=Cadence()
    def checked(s,request):
        if (s.connector is connector and request.status==RequestStatus.WAITING_FOR_REMOTE_KVS and
            request.request_id in s.finished_recving_kv_req_ids and request.request_id not in s.failed_recving_kv_req_ids):
            v=request.kv_transfer_params or {}
            if v.get("bw_cadence") is not None and not controller.acquire(request.request_id,v["transfer_id"],v["bw_cadence"]):
                return False
        return promote(s,request)
    def step(s,*args,**kwargs):
        if s.connector is not connector:return original(s,*args,**kwargs)
        controller.start(time.monotonic(),len(s.running),s.finished_recving_kv_req_ids)
        result=original(s,*args,**kwargs)
        batch=getattr(result.kv_connector_metadata,"bw_profile_batch",None)
        if controller.released:
            emit("cadence",controller.released,reason=controller.open,running=controller.active,sequence=controller.sequence,
                free=controller.free,wait=controller.reasons,step=batch[0] if batch else None,
                n=result.total_num_scheduled_tokens)
        controller.advance(result.total_num_scheduled_tokens,bool(batch))
        return result
    step.bw_cadence=True
    Scheduler._try_promote_blocked_waiting_request=checked
    Scheduler.schedule=step
    print("BW_D_CADENCE",controller.limit,signature,flush=True)
