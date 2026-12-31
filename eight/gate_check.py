from collections import namedtuple
from types import SimpleNamespace as S
from datetime import timedelta
from pathlib import Path
import json
import tempfile
import torch
import torch.distributed as dist
from vllm_patches.draft_gate import VerifyGate,wrap_proposal,admission

Draft=namedtuple("Draft","req_ids draft_token_ids")

def rank_check(rank,root):
    from vllm.distributed import parallel_state
    dist.init_process_group("gloo",init_method=(root/"rendezvous").as_uri(),rank=rank,world_size=4,timeout=timedelta(seconds=75))
    parallel_state.get_dp_group=lambda:S(cpu_group=dist.group.WORLD)
    try:
        from vllm_patches.mtp_join import width
        for queries in ((2,0,2,0),(1,0,1,0),(0,1,0,0),(1,2,0,0),(None,2,0,0),(0,0,0,0),(None,0,0,0)):
            idle=queries[rank]==0
            base=2 if idle else queries[rank]
            actual=width(idle,base)
            live=set(queries)-{0}
            assert actual==(next(iter(live)) if idle and len(live)==1 else None if idle and live else base)
        calls=[]
        def propose(batch,**kw):
            value=torch.tensor([rank+1],dtype=torch.int32)
            dist.all_reduce(value)
            assert value.item()==10
            calls.append(index)
            return torch.full((batch.num_reqs,1),11,dtype=torch.int64)
        gate=VerifyGate(4,rank)
        carries=[]
        def maintain(s,batch,args):
            carries.append(index)
        spec=wrap_proposal(S(draft_tokens=torch.empty(80,1,dtype=torch.int64),propose=propose),gate,maintain)
        results=[]
        steps=[(0,0,0),(3,1,0),(3,1,1),(64,4,2),(2,1,3),(2,4,0),(2,4,1),(1,4,2),(1,3,3),(8,0,0),
               (3,4,1224),(6,4,1225),(2,4,1226),(2,4,1227),(2,4,1228)]
        steps.extend([(2,4,1229),(2,4,1230)])
        expected=[1,2,4,5,6,8,9,10,12,16]
        for index,(upper,ranks,offset) in enumerate(steps):
            dummy=rank>=ranks
            n=upper if rank==0 and upper else 1
            names=[f"r-{rank}-{j}" for j in range(n)]
            if rank==3 and index==7:names[0]="late"
            starts=[offset]*n
            if index==3 and not dummy:
                starts=[offset if rank==0 and j<3 else 0 for j in range(n)]
            if index==11:starts=[offset if rank or j<3 else 0 for j in range(n)]
            imported={}
            if index==10:
                names=[f"seed-{rank}-{j}" for j in range(n)]
                imported=dict.fromkeys(names,1224)
            if index>10:names=[f"seed-{rank}-{j}" for j in range(n)]
            batch=S(num_reqs=n,req_ids=names,num_computed_tokens_np=starts,num_scheduled_tokens=[1]*n,num_draft_tokens=0,_bw_imported=imported)
            if index==13 and rank==2:admission.begin({"incoming","cancel"})
            if index==16 and rank==2:admission.begin([names[0]])
            result=spec.propose(batch,dp_sync=S(num_reqs=upper),dummy_run=dummy)
            if index==15 and rank==2:
                assert admission.next_step()
                admission.retire({"incoming","cancel"})
            if index==16:assert not admission.next_step()
            if dummy:assert not gate.valid
            enabled=index in expected
            assert (result==(11 if enabled else 0)).all().item(),(rank,index,result,gate.valid)
            if not dummy:
                order=list(reversed(names))
                if index==6 and rank==0:order=order[:1]
                out=gate.filter(Draft(order,result.tolist()[:len(order)]),Draft)
                assert out.draft_token_ids==([[11]]*len(order) if enabled else [[] for i in order])
            results.append(dict(dummy=dummy,forward=enabled,upper=upper,carry=index in carries))
        assert calls==expected
        assert gate.resumes==4 and gate.over_resumes==2 and carries==([3,11,13,14,15] if rank==3 else [3,7,11,13,14,15])
        (root/f"rank{rank}.json").write_text(json.dumps(dict(rank=rank,calls=calls,steps=results,kv_steps=carries,resumes=gate.resumes)))
    finally:dist.destroy_process_group()

if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir="/tmp",prefix="gate-") as folder:
        root=Path(folder)
        torch.multiprocessing.spawn(rank_check,args=(root,),nprocs=4,join=True)
        reports=[json.loads((root/f"rank{i}.json").read_text()) for i in range(4)]
        print("BW_GATE_CHECK",json.dumps(dict(backend="gloo",device="cpu",proposal="counter",ranks=reports)))
