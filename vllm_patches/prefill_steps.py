import time
import os
from collections import deque
from .handoff import emit

class BatchTimer:
    def __init__(self,event,clock=time.monotonic,side="P",rank=None):
        if side not in ("P","D"):raise ValueError(side)
        self.side=side
        self.rank=rank
        self.event=event
        self.clock=clock
        self.running=None
        self.pending=deque()

    def start(self,meta):
        self.poll()
        if not meta:return
        if self.running is not None:raise ValueError("nested forward")
        start=self.event(enable_timing=True)
        stop=self.event(enable_timing=True)
        begin=self.clock()
        start.record()
        self.running=(start,stop,begin,meta)

    def finish(self):
        if self.running:
            start,stop,begin,meta=self.running
            stop.record()
            self.pending.append((start,stop,begin,self.clock(),meta))
            self.running=None
        self.poll()

    def poll(self):
        while self.pending and self.pending[0][1].query():
            start,stop,begin,end,(step,n,ids,counts,scheduled)=self.pending.popleft()
            emit(self.side+("_rank_batch" if self.rank is not None else "_batch"),ids,step=step,n=n,counts=counts,scheduled=scheduled,host_start=begin,host_stop=end,
                 gpu_ms=start.elapsed_time(stop),rank=self.rank or 0)

class PrefillSteps:
    def __init__(self,vllm_config,role,kv_cache_config):
        super().__init__(vllm_config,role,kv_cache_config)
        self.trace_p=os.getenv("BW_STEPS")=="1" and vllm_config.kv_transfer_config.is_kv_producer
        self.trace_d=os.getenv("BW_D_STEPS")=="1" and not vllm_config.kv_transfer_config.is_kv_producer
        if self.trace_d and getattr(vllm_config.parallel_config,"data_parallel_size",1)!=1:
            raise ValueError("D step tracing supports a single TP group")
        self.trace_rank=None
        if os.getenv("BW_HET_PROFILE") and not vllm_config.kv_transfer_config.is_kv_producer and getattr(getattr(vllm_config,"parallel_config",None),"data_parallel_size",1)>1:
            self.trace_rank=vllm_config.parallel_config.data_parallel_rank
            self.trace_d=True
        self.pending_prompts={}
        self.pending_steps={}
        self.step_number=0
        self.batch_timer=None

    def register_kv_caches(self,kv_caches):
        r=super().register_kv_caches(kv_caches)
        if self.trace_p or self.trace_d:
            import torch
            from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
            if get_tensor_model_parallel_rank()==0:
                self.batch_timer=BatchTimer(torch.cuda.Event,side="D" if self.trace_d else "P",rank=self.trace_rank)
                print("BW_STEP_TIMER",self.batch_timer.side,flush=True)
        return r

    def register_prompt(self,request):
        if (self.trace_p or self.trace_d) and (tid:=(request.kv_transfer_params or {}).get("transfer_id")):
            self.pending_steps[request.request_id]=tid
            if self.trace_d:self.pending_prompts[request.request_id]=request

    def on_new_request(self,request):
        self.register_prompt(request)
        return super().on_new_request(request)

    def request_finished_all_groups(self,request,block_ids):
        if self.trace_p or self.trace_d:
            self.pending_steps.pop(request.request_id,None)
            self.pending_prompts.pop(request.request_id,None)
        return super().request_finished_all_groups(request,block_ids)

    def build_connector_meta(self,scheduler_output):
        result=super().build_connector_meta(scheduler_output)
        if (self.trace_p or self.trace_d) and scheduler_output.total_num_scheduled_tokens:
            items=[]
            for r,n in scheduler_output.num_scheduled_tokens.items():
                if not n or r not in self.pending_steps:continue
                tid=self.pending_steps[r]
                if self.trace_d:
                    req=self.pending_prompts[r]
                    remaining=req.num_prompt_tokens-req.num_computed_tokens
                    if remaining<=n:
                        self.pending_prompts.pop(r)
                        self.pending_steps.pop(r)
                    n=min(remaining,n)
                    if n<=0:continue
                items.append((tid,n))
            if items:
                self.step_number+=1
                result.bw_profile_batch=(self.step_number,scheduler_output.total_num_scheduled_tokens,
                    [v for v,n in items],[n for v,n in items],time.monotonic())
        return result

    def bind_connector_metadata(self,connector_metadata):
        r=super().bind_connector_metadata(connector_metadata)
        if self.batch_timer:self.batch_timer.start(getattr(connector_metadata,"bw_profile_batch",None))
        return r

    def wait_for_save(self):
        if self.batch_timer:self.batch_timer.finish()
        return super().wait_for_save()

    def clear_connector_metadata(self):
        if self.batch_timer:self.batch_timer.finish()
        return super().clear_connector_metadata()
