from vllm.v1.core.sched.scheduler import Scheduler
from vllm_patches.handoff import emit
from .reuse import eligible,lookup
from vllm_patches.prefill_priority import Interleave,can_yield,cold_cap


class AgentScheduler(Scheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.interleave=Interleave()

    def _mamba_block_aligned_split(self,request,num_new_tokens,num_new_local_computed_tokens=0,num_external_computed_tokens=0):
        p=request.kv_transfer_params or {}
        if p.get("bw_yield"):
            num_new_tokens=cold_cap(request,num_new_tokens,528)
        width=super()._mamba_block_aligned_split(request,num_new_tokens,num_new_local_computed_tokens,num_external_computed_tokens)
        if can_yield(request,528):
            decision=self.interleave.decide(self,request,width)
            if decision is not None:
                emit("P_yield",p["transfer_id"],**decision)
                return 0
        return width


class AgentDecodeScheduler(Scheduler):
    def _get_local_prefix_cache_hit(self,request):
        c=self.connector
        if c is None or not eligible(request,c.physical):
            return super()._get_local_prefix_cache_hit(request)
        return lookup(self.kv_cache_manager,request,c.physical,c.layout[0])

