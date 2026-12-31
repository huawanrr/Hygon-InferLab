import functools
from threading import Lock
import inspect
from operator import index as integer_index
import os
from collections import Counter
from .handoff import emit

class Admission:
    def __init__(self):
        self.outstanding=set()
        self.lock=Lock()

    def begin(self,ids):
        with self.lock:self.outstanding.update(ids)

    def retire(self,ids):
        with self.lock:self.outstanding.difference_update(ids)

    def next_step(self):
        with self.lock:return bool(self.outstanding)

admission=Admission()

def agreement(live,deny):
    import torch
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_dp_group
    group=get_dp_group().cpu_group
    vote=torch.tensor([int(live),int(deny),int(admission.next_step())],device="cpu",dtype=torch.int32)
    dist.all_reduce(vote,op=dist.ReduceOp.MAX,group=group)
    return int(vote[0]),bool(vote[1]),bool(vote[2])

class VerifyGate:
    def __init__(self,limit,rank,vote=agreement):
        if not 0<=limit or rank not in range(4):raise ValueError((limit,rank))
        self.limit=limit
        self.rank=rank
        self.vote=vote
        self.decisions=Counter()
        self.calls=Counter()
        self.step=0
        self.last=None
        self.pending=None
        self.valid={}
        self.kept=0
        self.resumes=0
        self.advance=False
        self.logged=None
        self.reason=None
        self.overflow=0
        self.over_resumes=0
        self.was_over=False
        self.transfer_ids={}

    def decide(self,sync,batch,dummy):
        if not dummy:self.pending=None
        padded=getattr(sync,"num_reqs",None)
        ids=() if dummy else tuple(batch.req_ids)
        self.advance=False
        if not ids:self.valid.clear()
        if not dummy:
            active=getattr(batch,"_bw_transfer_ids",{})
            fresh=set(getattr(batch,"_bw_new_ids",()))
            tickets={}
            for rid in ids:
                if rid in active:tickets[rid]=active[rid]
                elif rid not in fresh and rid in self.transfer_ids:tickets[rid]=self.transfer_ids[rid]
            self.transfer_ids=tickets
        if not padded or padded<0:
            self.valid.clear()
            if ids:
                self.pending=(ids,0,False)
            return False
        starts=() if dummy else batch.num_computed_tokens_np
        lengths=getattr(batch,"num_scheduled_tokens",None)
        imported=getattr(batch,"_bw_imported",{})
        proven={}
        for fresh in getattr(batch,"_bw_new_ids",()):self.valid.pop(fresh,None)
        width=getattr(batch,"num_draft_tokens_per_req",None)
        total=getattr(batch,"num_draft_tokens",None)
        shapes=(lengths is not None and len(lengths)==len(ids) and len(starts)==len(ids)
                and ((width is None and total==0) or
                    (width is not None and len(width)==len(ids) and sum(map(int,width))==total)))
        if shapes:
            for i,(key,start) in enumerate(zip(ids,starts)):
                start=int(start)
                length=int(lengths[i])
                lo,hi=self.valid.get(key,(0,-1))
                if start>=0 and length>0 and (start==0 or lo<=start<=hi or imported.get(key)==start):
                    drafts=int(width[i]) if width is not None else 0
                    if drafts==0 or drafts==1 and length==2:proven[key]=(start+length-drafts,start+length)
        live,blocked,*wait=self.vote(len(ids),len(proven)!=len(ids))
        joining=bool(wait and wait[0])
        upper=int(padded) if type(live) is bool else int(live)
        enabled=not joining and (not live or (0<upper<=self.limit and not blocked))
        reason="limit" if live and upper>self.limit else "import" if blocked else "join" if joining else "on"
        if not live:self.last=False if joining else None
        self.advance=bool(proven and not enabled)
        if ids:
            self.valid=proven
            self.pending=(ids,upper,enabled)
        if live:
            self.calls[enabled]+=1
            self.step+=1
            if enabled and self.last is False:self.resumes+=1
            if reason=="limit":
                self.overflow+=1
                self.was_over=True
            if enabled and self.was_over:
                self.over_resumes+=1
                self.was_over=False
            if enabled!=self.last or self.step%50==0 or reason!=self.reason:
                emit("draft_forward",[],rank=self.rank,upper=upper,padded=padded,enabled=enabled,step=self.step,blocked=bool(blocked),
                     calls=self.calls[True],skipped=self.calls[False],dummy=dummy,kv_steps=self.kept,resumes=self.resumes,
                     eligible=len(proven),local=len(ids),q=getattr(self,"width",None),full=None if dummy else getattr(self,"full",None),
                     reason=reason,over_steps=self.overflow,over_resumes=self.over_resumes)
            self.last=enabled
            self.reason=reason
        return enabled

    def filter(self,output,factory):
        if output is None:return None
        pending,self.pending=self.pending,None
        if pending is None:return output
        ids,upper,enable=pending
        keys=tuple(output.req_ids)
        tokens=output.draft_token_ids
        valid=set(ids)
        if len(keys)!=len(tokens) or len(keys)!=len(set(keys)):valid.clear()
        usable=[enable and key in valid for key in keys]
        self.decisions[True]+=sum(usable)
        self.decisions[False]+=len(keys)-sum(usable)
        if self.step%50==0 or self.logged!=(enable,self.reason):
            emit("draft_gate",[],rank=self.rank,limit=self.limit,upper=upper,enable=enable,step=self.step,
                 used=self.decisions[True],dropped=self.decisions[False],forwards=self.calls[True],bypassed=self.calls[False],
                 kv_steps=self.kept,resumes=self.resumes,reason=self.reason,over_steps=self.overflow,over_resumes=self.over_resumes)
            self.logged=enable,self.reason
        if len(keys)==len(tokens) and all(usable):return output
        return factory(output.req_ids,[tokens[i] if ok else [] for i,ok in enumerate(usable)])

def commit_tickets(batch,gate):
    widths=getattr(batch,"num_draft_tokens_per_req",None)
    keys=batch.req_ids
    if widths is None:return [],"missing_widths"
    if len(keys)!=batch.num_reqs or len(set(keys))!=len(keys):return [],"invalid_requests"
    try:widths=tuple(map(integer_index,widths))
    except (TypeError,ValueError,OverflowError):return [],"invalid_widths"
    if len(widths)!=len(keys) or any(x not in (0,1) for x in widths):return [],"invalid_widths"
    if sum(widths)!=batch.num_draft_tokens:return [],"count_mismatch"
    tickets=[gate.transfer_ids.get(key) for key,n in zip(keys,widths) if n]
    bound=[t for t in tickets if isinstance(t,str) and t]
    if len(set(bound))!=len(bound):return [],"duplicate_ticket"
    if not bound:return [],"untracked"
    return bound,"complete" if len(bound)==len(tickets) else "partial"

def wrap_proposal(spec,gate,advance=None,state=None):
    prior=spec.propose
    signature=inspect.signature(prior)
    @functools.wraps(prior)
    def propose(input_batch,*args,**kwargs):
        options=kwargs
        if args:
            bound=signature.bind(input_batch,*args,**kwargs)
            bound.apply_defaults()
            options={**kwargs,**bound.arguments}
        if not options.get("dummy_run",False):admission.retire(input_batch.req_ids)
        if gate.decide(options.get("dp_sync"),input_batch,options.get("dummy_run",False)):
            gate.previous_kv=None
            return prior(input_batch,*args,**kwargs)
        if state is not None and not options.get("dummy_run",False) and input_batch.num_draft_tokens:
            from .draft_cache import canonicalize
            canonicalize(state,input_batch)
            tickets,attribution=commit_tickets(input_batch,gate)
            emit("draft_commit",tickets,rank=gate.rank,step=gate.step,reason=gate.reason,n=input_batch.num_reqs,
                 drafts=input_batch.num_draft_tokens,attribution=attribution)
        if gate.advance:
            if advance is None:gate.valid.clear()
            else:
                extent=advance(spec,input_batch,options)
                gate.kept+=1
                shape=(gate.reason,getattr(input_batch,"num_tokens",0),getattr(input_batch,"num_tokens_after_padding",0))
                if extent is not None and (gate.kept<=4 or gate.kept%50==0 or shape!=getattr(gate,"previous_kv",None)):
                    emit("draft_kv",[],rank=gate.rank,reason=gate.reason,step=gate.step,n=input_batch.num_tokens,
                         padded=input_batch.num_tokens_after_padding,extent=extent,reqs=input_batch.num_reqs)
                gate.previous_kv=shape
        n=getattr(input_batch,"num_reqs",0)
        return spec.draft_tokens[:n,:1].fill_(0)
    spec.propose=propose
    spec._bw_gate=gate
    return spec

def install(module):
    cls=module.GPUModelRunner
    limit=int(os.environ["BW_VERIFY_LIMIT"])
    init=module.init_speculator
    take=cls.take_draft_token_ids
    capture=cls.capture_model
    dummy=cls._dummy_run
    prepare=getattr(cls,"prepare_inputs",None)
    gather=getattr(cls,"gather_batch_req_state",None)
    native=os.getenv("BW_MTP_JOIN")=="1"
    if native:
        from . import mtp_join
        if not gather or not prepare or os.getenv("BW_FIRST_GRAPH")=="1" or os.getenv("BW_PEER_PLE")!="1":
            raise ValueError("bad native MTP profile")
        mtp_join.install(module)
    if gather:
        @functools.wraps(gather)
        def collect(self,scheduler_output,dummy_run):
            state,q=gather(self,scheduler_output,dummy_run)
            gate=getattr(getattr(self,"speculator",None),"_bw_gate",None)
            if gate is not None:
                if native:state,q=mtp_join.classify(self,module,gate,scheduler_output,state,q,dummy_run)
                size=q if native and dummy_run else scheduler_output.total_num_scheduled_tokens
                count=len(scheduler_output.num_scheduled_tokens)
                key=(dummy_run,q)
                if gate.step and key!=getattr(gate,"shape",None):
                    emit("draft_shape",[],rank=gate.rank,dummy=dummy_run,q=q,n=size,reqs=count,step=gate.step)
                gate.shape=key
                gate.width=q
            return state,q
    if prepare:
        @functools.wraps(prepare)
        def inputs(self,scheduler_output,batch_req_state,batch_desc):
            gate=getattr(getattr(self,"speculator",None),"_bw_gate",None)
            if native and gate is not None:
                mtp_join.stage(self,gate,scheduler_output,batch_req_state,batch_desc,batch_desc.cg_mode==module.CUDAGraphMode.FULL)
            batch=prepare(self,scheduler_output,batch_req_state,batch_desc)
            imported=getattr(scheduler_output.kv_connector_metadata,"bw_imported",None) or {}
            batch._bw_imported={rid:v[0] for rid,v in imported.items()}
            batch._bw_transfer_ids={rid:v[1] for rid,v in imported.items()}
            batch._bw_new_ids=tuple(r.req_id for r in scheduler_output.scheduled_new_reqs)
            if gate is not None:
                gate.full=batch_desc.cg_mode==module.CUDAGraphMode.FULL
                if gate.full and getattr(gate,"width",None) in (1,2):
                    if batch.num_tokens_after_padding!=gate.width*batch.num_reqs_after_padding:
                        raise ValueError("inconsistent native decode descriptor")
            if imported:
                emit("draft_import",[v[1] for v in imported.values()],n=len(imported),
                     local=[v[2] for v in imported.values()],tokens=[v[0] for v in imported.values()],
                     graph=batch_desc.cg_mode==module.CUDAGraphMode.FULL)
            return batch
    if hasattr(cls,"_bw_policy"):raise RuntimeError("duplicate hook")
    cls._bw_policy=limit

    @functools.wraps(init)
    def create(cfg,device):
        p=cfg.parallel_config
        if (p.data_parallel_size!=4 or p.tensor_parallel_size!=1 or cfg.num_speculative_tokens!=1 or
            cfg.scheduler_config.async_scheduling or cfg.speculative_config.method!="mtp" or
            getattr(cfg.speculative_config,"draft_sample_method","greedy")=="probabilistic"):
            raise ValueError("gate requires synchronous TP1 DP4 greedy MTP1")
        spec=init(cfg,device)
        if spec.draft_tokens.ndim!=2 or spec.draft_tokens.size(1)!=1:raise ValueError("unsupported draft buffer")
        if getattr(getattr(cfg,"model_config",None),"enforce_eager",False):
            raise ValueError("draft gate requires post-capture activation")
        spec._bw_rank=p.data_parallel_rank
        return spec

    @functools.wraps(capture)
    def activate(self,*,profile_only=False):
        size=capture(self,profile_only=profile_only)
        if not profile_only:
            spec=self.speculator
            if hasattr(spec,"_bw_gate"):raise RuntimeError("draft gate is already active")
            from .draft_cache import advance
            state=self.model_state if native else None
            if native and not getattr(state,"_align_mode",False):raise ValueError("MTP requires aligned Mamba")
            wrap_proposal(spec,VerifyGate(limit,spec._bw_rank),advance,state)
            print("BW_VERIFY_GATE",spec._bw_rank,limit,flush=True)
        return size

    @functools.wraps(take)
    def advanced(self):
        out=take(self)
        gate=getattr(getattr(self,"speculator",None),"_bw_gate",None)
        return gate.filter(out,module.DraftTokenIds) if gate is not None else out
    @functools.wraps(dummy)
    def idle(self,num_tokens,*args,**kwargs):
        if not args and num_tokens in (1,2) and kwargs=={"uniform_decode":True}:
            gate=getattr(getattr(self,"speculator",None),"_bw_gate",None)
            if not native and gate is not None and gate.last is not True:
                return dummy(self,1,uniform_decode=False)
        return dummy(self,num_tokens,*args,**kwargs)
    if gather:cls.gather_batch_req_state=collect
    if prepare:cls.prepare_inputs=inputs
    cls.capture_model=activate
    cls._dummy_run=idle
    module.init_speculator=create
    cls.take_draft_token_ids=advanced
