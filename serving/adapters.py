class PeerEmbedding:
    def __init__(self,num_embeddings,embedding_dim,*args,**kwargs):
        import torch
        from vllm.distributed.parallel_state import get_dp_group
        group=get_dp_group()
        if group.world_size!=4 or num_embeddings%512 or embedding_dim!=128:
            raise ValueError("Expected DP4 and a 128-wide PLE table")
        part=num_embeddings//4
        super().__init__(part,embedding_dim,*args,**kwargs)
        if self.tp_size!=1 or self.params_dtype!=torch.bfloat16 or self.weight.shape[0]<part:
            raise ValueError("Expected a BF16 TP1 PLE shard")
        self.org_vocab_size=num_embeddings
        self.bw_part=part
        self.bw_rank=group.rank_in_group
        self.bw_group=group.cpu_group
        self.bw_seen={}
        self.bw_rows=0
        self.bw_ready=None

    def weight_loader(self,param,loaded_weight,checkpoint_start=None):
        import torch
        from vllm.models.qwen4_exp.common.ple import copy_ple_embedding_shard_
        from vllm_patches.shard_ple import Peers
        piece=self.org_vocab_size//128
        if (type(checkpoint_start) is not int or not 0<=checkpoint_start<self.org_vocab_size
              or checkpoint_start%piece or tuple(loaded_weight.shape)!=(piece,self.embedding_dim)
              or checkpoint_start in self.bw_seen or self.bw_ready is not None):
            raise ValueError("Invalid PLE shard")
        lo=self.bw_rank*self.bw_part
        self.bw_rows+=copy_ple_embedding_shard_(param,loaded_weight,checkpoint_start=checkpoint_start,
            tp_start=lo,tp_end=lo+self.bw_part)
        idx=[0,piece//2,piece-1]
        self.bw_seen[checkpoint_start]=loaded_weight[idx].to(device="cpu",dtype=param.dtype).clone()
        if len(self.bw_seen)==128:
            if self.bw_rows!=self.bw_part:raise ValueError("Incomplete local PLE shard")
            peers=Peers(param,self.org_vocab_size,self.bw_part,self.bw_group)
            ids=[start+i for start in self.bw_seen for i in idx]
            expected=torch.cat(list(self.bw_seen.values()),dim=0)
            actual=peers(torch.tensor(ids,device=param.device)).cpu()
            if not torch.equal(actual.view(torch.int16),expected.view(torch.int16)):
                raise ValueError("Peer PLE verification failed")
            self.bw_ready=peers
            self.bw_seen.clear()
            from .readiness import attest
            attest("peers",self.bw_rank,rows=self.bw_rows,checked=len(ids),imports=len(peers.imports))
            print("AGENT_PEERS_READY",self.bw_rank,self.bw_rows,len(ids),len(peers.imports),flush=True)

    def forward(self,input_):
        if self.bw_ready is None:raise RuntimeError("Missing PLE weights")
        return self.bw_ready(input_)


class JoinRunner:
    def gather_batch_req_state(self,scheduler_output,dummy_run):
        from vllm_patches.first_graph import selected
        state,width=super().gather_batch_req_state(scheduler_output,dummy_run)
        if not dummy_run and self.decode_query_len==1 and width is None and selected(scheduler_output,state):
            return state,1
        return state,width

    def prepare_inputs(self,scheduler_output,batch_req_state,batch_desc):
        from vllm_patches.first_graph import selected
        from vllm_patches.handoff import emit
        from vllm.config.compilation import CUDAGraphMode
        chosen=selected(scheduler_output,batch_req_state) if self.decode_query_len==1 else ()
        batch=super().prepare_inputs(scheduler_output,batch_req_state,batch_desc)
        if chosen:
            graph=batch_desc.cg_mode==CUDAGraphMode.FULL
            if graph:
                if batch.num_tokens!=batch.num_reqs or batch.num_tokens_after_padding!=batch.num_reqs_after_padding:
                    raise ValueError("Unexpected handoff shape")
                batch.is_prefilling_np=batch.is_prefilling_np.copy()
                batch.is_prefilling_np.fill(False)
                batch.has_prefill=False
            emit("agent_join",list(chosen),graph=graph,n=batch.num_tokens,padded=batch.num_tokens_after_padding)
        return batch


class MTPRunner(JoinRunner):
    def capture_model(self,*,profile_only=False):
        from types import SimpleNamespace
        from vllm_patches.mtp_join import align
        from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
        self.dispatch_mtp=dispatch_cg_and_sync_dp
        size=super().capture_model(profile_only=profile_only)
        if not profile_only:
            cfg=self.vllm_config
            if (self.decode_query_len!=2 or cfg.num_speculative_tokens!=1 or self.parallel_config.data_parallel_size!=4
                    or self.parallel_config.tensor_parallel_size!=1 or cfg.scheduler_config.async_scheduling
                    or cfg.speculative_config.method!="mtp" or not self.speculator
                    or not getattr(self.model_state,"_align_mode",False)):
                raise ValueError("Expected synchronous DP4 MTP1 with aligned Mamba")
            self.mtp_state=SimpleNamespace(rank=self.dp_rank,inputs=None)
            self.dispatch_mtp=align(dispatch_cg_and_sync_dp)
            from .readiness import attest
            attest("mtp",self.dp_rank,width=self.decode_query_len)
            print("AGENT_MTP_READY",self.dp_rank,flush=True)
        return size

    def dispatch_mtp(self,*args,**kwargs):
        from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
        return dispatch_cg_and_sync_dp(*args,**kwargs)

    def gather_batch_req_state(self,scheduler_output,dummy_run):
        from vllm.v1.worker.gpu import model_runner
        from vllm_patches.mtp_join import classify
        state,q=super().gather_batch_req_state(scheduler_output,dummy_run)
        if hasattr(self,"mtp_state"):
            state,q=classify(self,model_runner,self.mtp_state,scheduler_output,state,q,dummy_run)
        return state,q

    def prepare_inputs(self,scheduler_output,batch_req_state,batch_desc):
        from vllm.config.compilation import CUDAGraphMode
        from vllm_patches.handoff import emit
        from vllm_patches.mtp_join import stage
        from vllm_patches.draft_gate import admission
        full=batch_desc.cg_mode==CUDAGraphMode.FULL
        if hasattr(self,"mtp_state"):
            stage(self,self.mtp_state,scheduler_output,batch_req_state,batch_desc,full)
        batch=super().prepare_inputs(scheduler_output,batch_req_state,batch_desc)
        imported=getattr(scheduler_output.kv_connector_metadata,"bw_imported",None) or {}
        admission.retire(batch.req_ids)
        if imported:
            emit("draft_import",[v[1] for v in imported.values()],rank=self.dp_rank,
                 local=[v[2] for v in imported.values()],tokens=[v[0] for v in imported.values()],graph=full)
        return batch

