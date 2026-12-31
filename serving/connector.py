import contextlib
import json
import time
from vllm_patches.hetero import HeteroConnector
from vllm_patches.prefill_steps import PrefillSteps
from vllm_patches.first_graph import candidate
from vllm_patches.handoff import emit
from .protocol import prompt_matches
from .tickets import Ticket
from .reuse import verify_dest
from vllm_patches.pages import retain_layout


class TicketOwner:
    def on_new_request(self,request):
        p=request.kv_transfer_params or {}
        tid=p.get("transfer_id")
        if not tid:return super().on_new_request(request)
        ticket=Ticket(self.root,tid)
        usable=prompt_matches(p,request.prompt_token_ids,self.producer)
        if self.producer:
            if not usable:
                p["do_remote_decode"]=False
                emit("agent_reject",tid,source="P")
            return super().on_new_request(request)
        offered=False
        with ticket.lock() as f:
            if usable and ticket.state(f)==b"P":
                with contextlib.suppress(ValueError,OSError,KeyError,TypeError):
                    msg=json.loads(ticket.entry.read_bytes())
                    offered=(msg["n"]==p["bw_size"] and msg["proof"]==p["bw_expected_proof"]
                        and msg.get("whole") is True and msg["until"]-time.monotonic()>3
                        and not ticket.ack.exists())
            if offered:
                ticket.set(f,b"D")
                p["bw_first"]=request.prompt_token_ids[-1]
                emit("agent_import",tid,n=p["bw_size"],rank=self.rank)
                return super().on_new_request(request)
        result=ticket.cancel()
        p.update(bw_skip=True,bw_whole=False,bw_join=False,bw_cut=0,do_remote_prefill=False)
        self.register_prompt(request)
        emit("agent_recompute",tid,reason="no_offer" if usable else "prompt",state=result)
        emit("D_in",tid,n=request.num_prompt_tokens,cut=0)

    def request_finished_all_groups(self,request,block_ids):
        p=request.kv_transfer_params or {}
        tid=p.get("transfer_id")
        if tid:
            ticket=Ticket(self.root,tid)
            if self.producer:
                with ticket.lock() as f:
                    if ticket.state(f)!=b"P":
                        p["do_remote_decode"]=False
                        emit("agent_cancelled",tid,at="publish")
                    return super().request_finished_all_groups(request,block_ids)
            if p.get("do_remote_prefill") and ticket.abort_unallocated():
                emit("agent_cancelled",tid,at="unallocated")
        return super().request_finished_all_groups(request,block_ids)

    def update_connector_output(self,connector_output):
        retired=[self.waiting[rid][0] for rid in connector_output.finished_sending or () if rid in self.waiting]
        for tid in retired:Ticket(self.root,tid).retire()
        return super().update_connector_output(connector_output)


class AgentConnector(TicketOwner,PrefillSteps,HeteroConnector):
    def __init__(self,vllm_config,role,kv_cache_config):
        super().__init__(vllm_config,role,kv_cache_config)
        if self.mtp or self.physical!=(528 if self.producer else 1056):
            raise ValueError("Unexpected HMA layout")
        self.rank=vllm_config.parallel_config.data_parallel_rank
        if not self.producer:
            self.trace_d=True
            self.layout=retain_layout(kv_cache_config,self.physical)
        print("AGENT_CONNECTOR",self.producer,self.rank,self.physical,flush=True)

    def destination(self,blocks,params,count):
        ids=super().destination(blocks,params,count)
        if count and not self.producer and params.get("bw_join"):
            verify_dest(params,ids,count,self.physical,self.layout)
        return ids

    def build_connector_meta(self,scheduler_output):
        joins={}
        if not self.producer:
            for rid,n in scheduler_output.num_scheduled_tokens.items():
                req=self.pending_prompts.get(rid)
                if req is not None and (item:=candidate(req,n)):
                    joins[rid]=item
        meta=super().build_connector_meta(scheduler_output)
        if joins:meta.bw_joins=joins
        return meta

    def shutdown(self):
        try:
            if self.receiver is not None:
                current,self.receiver=self.receiver,None
                current.close()
        finally:
            close=getattr(super(),"shutdown",None)
            if close:close()
