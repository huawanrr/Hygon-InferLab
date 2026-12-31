import json
from pathlib import Path
from collections import Counter
from control_plane import ActiveKVHintEngine,SessionPrefixIndexer,RestoreVsRecomputeCostModel,HeterogeneousPPDRouter,WorkerState
from benchmarks.trace_replayer.trace_gen import generate_trace

def simulate(shift):
    trace=generate_trace(64,traffic_shift=shift,arrival_span_s=3600 if shift else 60)
    idx=SessionPrefixIndexer()
    hints=ActiveKVHintEngine(idx)
    counts=Counter()
    model=RestoreVsRecomputeCostModel.from_m0_results(*[json.loads(Path(f"results/m0_{n}.json").read_text()) for n in ("h2d_agg","nvme","pd_kv_transfer")])
    router=HeterogeneousPPDRouter(idx,model,{"P":WorkerState("P","prefill")},{"D":WorkerState("D","decode")})
    for e in trace["events"]:
        sid=e["session_id"]
        kind=e["event"]
        counts[kind]+=1
        if kind=="request":
            a=idx.best_anchor(sid)
            delta=e["prompt_tokens"]-(a.prefix_len if a else 0)
            decision=router.route(sid,e["prompt_tokens"],max(0,delta),enable_admission=False)
            counts[decision.path]+=1
            counts["restore"]+=int(decision.use_restore)
            name=f"{sid}/{e['turn']}"
            idx.register_block(name,a.frontier_block_id if a else None,e["prompt_tokens"]+e["output_tokens"],"HBM","D")
            idx.bind_session_frontier(sid,"D","HBM",name)
        elif kind=="tool_wait":
            for hint in hints.on_tool_wait(sid,e["est_wait_s"]):
                if hint.action=="DEMOTE":
                    for bid in hint.block_ids:
                        idx.blocks[bid].tier="DRAM"
                    for a in idx.get_anchors(sid): a.tier="DRAM"
        elif kind=="wakeup":
            for hint in hints.on_wakeup(sid,"D"):
                for bid in hint.block_ids: idx.blocks[bid].tier="HBM"
                for a in idx.get_anchors(sid): a.tier="HBM"
        elif kind=="close":
            hints.on_close(sid)
        else:
            taken=hints.on_compaction(sid,e["keep_prefix_tokens"])
            counts["obsolete_removed"]+=sum(len(h.block_ids) for h in taken if h.action=="AUTO_REMOVE")
    counts.update(h.action for h in hints.hint_log)
    counts["leaked"]=sum(not b.evicted or b.refcount!=0 for b in idx.blocks.values())
    assert not idx.sessions and not counts["leaked"] and not any(idx.block_to_sessions.values())
    return dict(trace=trace["meta"],counts=counts)

if __name__=="__main__":
    print(json.dumps([simulate(False),simulate(True)],indent=2))
