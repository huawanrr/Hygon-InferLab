"""Unit & multi-turn simulation tests for bw1000-agentic-inference control plane."""
import sys
import unittest

from pathlib import Path

project=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(project))
sys.path.insert(0,str(project/"benchmarks"/"trace_replayer"))

from control_plane import (
    SessionPrefixIndexer,
    RestoreVsRecomputeCostModel,
    HeterogeneousPPDRouter,
    WorkerState,
    ActiveKVHintEngine,
    BlockTag,
)
from trace_gen import generate_trace


class TestSessionIndexer(unittest.TestCase):
    def test_shared_prefix_protected_and_reverse_eviction(self):
        idx = SessionPrefixIndexer()
        idx.register_block("sys0", None, 4096, "HBM", "P0", is_shared=True)
        idx.register_block("a1", "sys0", 12000, "HBM", "P0", deltanet_ckpt_id="dn_a1")
        idx.register_block("a2", "a1", 24000, "HBM", "P0", deltanet_ckpt_id="dn_a2")
        idx.register_block("b1", "sys0", 10000, "HBM", "P0", deltanet_ckpt_id="dn_b1")
        idx.bind_session_frontier("sessA", "P0", "HBM", "a2")
        idx.bind_session_frontier("sessB", "P0", "HBM", "b1")
        self.assertEqual(idx.blocks["sys0"].refcount, 2)
        removable = idx.truncate_session_suffix("sessA", keep_prefix_len=4096)
        self.assertEqual(set(removable), {"a1", "a2"})
        self.assertEqual(idx.blocks["sys0"].refcount, 2)
        self.assertEqual(idx.best_anchor("sessA").frontier_block_id, "sys0")
        affected = idx.on_block_evicted("sys0")
        self.assertEqual(set(affected), {"sessA", "sessB"})
        self.assertIsNone(idx.best_anchor("sessA"))

    def test_lease_protects_in_flight_read_during_compaction(self):
        idx = SessionPrefixIndexer()
        idx.register_block("p0", None, 8192, "DRAM", "P0")
        idx.register_block("p1", "p0", 16384, "DRAM", "P0")
        idx.bind_session_frontier("s1", "P0", "DRAM", "p1")
        self.assertTrue(idx.reserve_read("p1"))
        hints = ActiveKVHintEngine(idx).on_compaction("s1", keep_prefix_tokens=8192)
        self.assertFalse(idx.blocks["p1"].evicted)
        self.assertTrue(idx.blocks["p1"].pending_remove)
        self.assertTrue(any(h.action == "UNPIN" for h in hints))
        self.assertTrue(idx.release_read("p1"))
        self.assertTrue(idx.blocks["p1"].evicted)


class TestCostModel(unittest.TestCase):
    def test_crossover_ordering_and_congestion_flip(self):
        cm = RestoreVsRecomputeCostModel(bw_hbm_p2p_GBps=150.0, bw_dram_GBps=47.11, bw_nvme_GBps=6.422)
        self.assertLessEqual(cm.crossover_tokens("HBM"), cm.crossover_tokens("DRAM"))
        self.assertLessEqual(cm.crossover_tokens("DRAM"), cm.crossover_tokens("NVME"))
        self.assertTrue(cm.decide(4096, "DRAM", queue_bytes=0).should_restore)
        self.assertFalse(cm.decide(4096, "DRAM", queue_bytes=80 * 1024**3).should_restore)


class TestHybridTaggingAndPPD(unittest.TestCase):
    def test_deltanet_tagging_rules(self):
        eng = ActiveKVHintEngine(SessionPrefixIndexer(), min_deltanet_spill_tokens=2048)
        self.assertFalse(eng.should_admit_to_ssd(BlockTag("DeltaNet_State", 1024, 0))[0])
        self.assertFalse(eng.should_admit_to_ssd(BlockTag("DeltaNet_State", 16384, 512))[0])
        self.assertTrue(eng.should_admit_to_ssd(BlockTag("DeltaNet_State", 16384, 0))[0])
        self.assertTrue(eng.should_admit_to_ssd(BlockTag("QSA_KV", 4096, 1024))[0])

    def test_ppd_gate_and_admission_shed(self):
        idx = SessionPrefixIndexer()
        idx.register_block("warm_d0", None, 40000, "HBM", "D0")
        idx.bind_session_frontier("s1", "D0", "HBM", "warm_d0")
        p_pool = {"P0": WorkerState("P0", "prefill", active_requests=2)}
        d_pool = {"D0": WorkerState("D0", "decode", active_requests=4, kv_pressure=0.4, step_tpot_ms=20.0)}
        router = HeterogeneousPPDRouter(idx, RestoreVsRecomputeCostModel(), p_pool, d_pool)
        self.assertEqual(router.route("s1", 41000, 1000, enable_ppd=True).path, "PPD")
        self.assertEqual(router.route("s1", 48000, 8000, enable_ppd=True).path, "PD")
        p_pool["P0"].kv_pressure = 0.99
        self.assertEqual(router.route("s_new", 32000, 32000, enable_ppd=True, enable_admission=True).path, "SHED")


class TestSimulation64Sessions(unittest.TestCase):
    def test_active_kv_vs_passive_lru_on_64_sessions(self):
        trace = generate_trace(num_sessions=64, seed=2026, arrival_span_s=30.0)
        idx = SessionPrefixIndexer()
        hints_eng = ActiveKVHintEngine(idx)
        p_pool = {f"P{i}": WorkerState(f"P{i}", "prefill", capacity=16) for i in range(4)}
        d_pool = {f"D{i}": WorkerState(f"D{i}", "decode", capacity=32) for i in range(4)}
        router = HeterogeneousPPDRouter(idx, RestoreVsRecomputeCostModel(), p_pool, d_pool, ppd_max_delta_tokens=2048, ppd_hit_threshold=0.88)

        passive_live = active_live = passive_peak = active_peak = ppd_hits = pd_hits = removed = seq = 0
        sess_blocks = {}
        for ev in trace["events"]:
            et, sid = ev["event"], ev["session_id"]
            if et == "tool_wait":
                hints_eng.on_tool_wait(sid, ev["est_wait_s"])
            elif et == "wakeup":
                hints_eng.on_wakeup(sid, "P0")
            elif et in ("compaction", "history_rewrite", "tools_break"):
                for h in hints_eng.on_compaction(sid, ev.get("keep_prefix_tokens", 0)):
                    if h.action == "AUTO_REMOVE":
                        removed += len(h.block_ids)
                        active_live = max(0, active_live - len(h.block_ids))
            elif et == "close":
                for h in hints_eng.on_close(sid):
                    if h.action == "AUTO_REMOVE":
                        removed += len(h.block_ids)
                        active_live = max(0, active_live - len(h.block_ids))
            elif et == "request":
                dec = router.route(sid, ev["prompt_tokens"], ev["delta_tokens"], enable_ppd=True, enable_admission=False)
                ppd_hits += (dec.path == "PPD")
                pd_hits += (dec.path != "PPD")
                seq += 1
                bid = f"blk_{seq}"
                idx.register_block(bid, sess_blocks.get(sid), ev["prompt_tokens"], "HBM", dec.decode_worker or "D0")
                idx.bind_session_frontier(sid, dec.decode_worker or "D0", "HBM", bid)
                sess_blocks[sid] = bid
                passive_live += 1
                active_live += 1
                passive_peak = max(passive_peak, passive_live)
                active_peak = max(active_peak, active_live)

        red = 1.0 - (active_peak / passive_peak)
        print(f"\n[SIM 64-SESS] passive_peak={passive_peak}, active_peak={active_peak} ({red*100:.1f}% lower), removed={removed}, ppd={ppd_hits}, pd={pd_hits}")
        self.assertGreater(removed, 100)
        self.assertLess(active_peak, passive_peak)
        self.assertGreater(ppd_hits, 0)


if __name__ == "__main__":
    unittest.main()
