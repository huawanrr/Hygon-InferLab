"""HeterogeneousPPDRouter & AdmissionControl for 4P4D / 2P6D Agentic serving."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from .session_indexer import SessionPrefixIndexer
from .cost_model import RestoreVsRecomputeCostModel


@dataclass
class WorkerState:
    worker_id: str
    role: str  # "prefill" | "decode"
    active_requests: int = 0
    queued_tokens: int = 0
    kv_pressure: float = 0.0
    step_tpot_ms: float = 18.0
    capacity: int = 32


@dataclass
class RouteDecision:
    admitted: bool
    path: str                      # "PPD" | "PD" | "SHED"
    prefill_worker: Optional[str]
    decode_worker: Optional[str]
    matched_prefix_len: int
    use_restore: bool
    restore_tier: Optional[str]
    reason: str


class AdmissionControl:
    """TTFT-budget admission control with early shed."""
    def __init__(self, ttft_slo_ms: float = 1500.0, tpot_slo_ms: float = 40.0, max_kv_pressure: float = 0.96):
        self.ttft_slo_ms = ttft_slo_ms
        self.tpot_slo_ms = tpot_slo_ms
        self.max_kv_pressure = max_kv_pressure

    def check(self, est_exec_ms: float, est_queue_ms: float, kv_pressure: float) -> tuple[bool, str]:
        if kv_pressure >= self.max_kv_pressure:
            return False, "shed_kv_pressure"
        queue_budget_ms = self.ttft_slo_ms - est_exec_ms
        if queue_budget_ms < 0:
            return False, "shed_exec_exceeds_slo"
        if est_queue_ms > queue_budget_ms:
            return False, "shed_queue_exceeds_budget"
        return True, "admitted"


class HeterogeneousPPDRouter:
    """Three-gate PPD shortcut + 3-tier fallback routing."""
    def __init__(
        self,
        indexer: SessionPrefixIndexer,
        cost_model: RestoreVsRecomputeCostModel,
        prefill_workers: Dict[str, WorkerState],
        decode_workers: Dict[str, WorkerState],
        ppd_hit_threshold: float = 0.90,
        ppd_max_delta_tokens: int = 2048,
        ppd_tpot_budget_ms: float = 38.0,
        cache_load_tolerance: float = 0.35,
        ttft_slo_ms: float = 1500.0,
        tpot_slo_ms: float = 40.0,
    ) -> None:
        self.indexer = indexer
        self.cost_model = cost_model
        self.prefill_workers = prefill_workers
        self.decode_workers = decode_workers
        self.ppd_hit_threshold = ppd_hit_threshold
        self.ppd_max_delta_tokens = ppd_max_delta_tokens
        self.ppd_tpot_budget_ms = ppd_tpot_budget_ms
        self.cache_load_tolerance = cache_load_tolerance
        self.admission = AdmissionControl(ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms)
        self.session_decode_binding: Dict[str, str] = {}

    def _avg_load(self, pool: Dict[str, WorkerState]) -> float:
        return sum(w.active_requests for w in pool.values()) / len(pool) if pool else 0.0

    def _select_least_loaded(self, pool: Dict[str, WorkerState]) -> WorkerState:
        return min(pool.values(), key=lambda w: (w.active_requests / max(w.capacity, 1), w.queued_tokens, w.kv_pressure))

    def _select_decode_for_pd(self, session_id: str) -> WorkerState:
        bound = self.session_decode_binding.get(session_id)
        if bound and bound in self.decode_workers:
            w = self.decode_workers[bound]
            if w.kv_pressure < 0.92 and w.active_requests < w.capacity:
                return w
        w = self._select_least_loaded(self.decode_workers)
        self.session_decode_binding[session_id] = w.worker_id
        return w

    def _select_prefill(self, session_id: str, prompt_tokens: int) -> tuple[WorkerState, int, str]:
        anchors = self.indexer.get_anchors(session_id)
        avg_load = max(self._avg_load(self.prefill_workers), 1.0)
        best_worker, best_score, best_hit, best_tier = None, -1e9, 0, "MISS"
        for a in anchors:
            if a.worker_id not in self.prefill_workers:
                continue
            w = self.prefill_workers[a.worker_id]
            if w.active_requests > avg_load * (1.0 + self.cache_load_tolerance):
                continue
            hit_ratio = a.prefix_len / max(prompt_tokens, 1)
            tier_bonus = {"HBM": 0.3, "DRAM": 0.15, "NVME": 0.05}.get(a.tier, 0.0)
            score = hit_ratio + tier_bonus - 0.1 * (w.active_requests / max(w.capacity, 1))
            if score > best_score:
                best_worker, best_score, best_hit, best_tier = w, score, min(a.prefix_len, prompt_tokens), a.tier
        if best_worker is not None:
            return best_worker, best_hit, best_tier
        return self._select_least_loaded(self.prefill_workers), 0, "MISS"

    def route(
        self,
        session_id: str,
        prompt_tokens: int,
        delta_tokens: int,
        enable_ppd: bool = True,
        enable_admission: bool = True,
    ) -> RouteDecision:
        if enable_ppd and delta_tokens <= self.ppd_max_delta_tokens:
            for a in self.indexer.get_anchors(session_id):
                if a.tier != "HBM" or a.worker_id not in self.decode_workers:
                    continue
                dw = self.decode_workers[a.worker_id]
                hit_len = min(a.prefix_len, prompt_tokens)
                hit_ratio = hit_len / max(prompt_tokens, 1)
                est_delta_ms = self.cost_model.estimate_prefill_ms(delta_tokens) * 0.25
                if (
                    hit_ratio >= self.ppd_hit_threshold
                    and (dw.step_tpot_ms + est_delta_ms * 0.08) <= self.ppd_tpot_budget_ms
                    and dw.kv_pressure < 0.90
                ):
                    self.session_decode_binding[session_id] = dw.worker_id
                    return RouteDecision(True, "PPD", None, dw.worker_id, hit_len, False, "HBM", "ppd_local_warm_short_delta")

        pw, hit_len, hit_tier = self._select_prefill(session_id, prompt_tokens)
        best_global = self.indexer.best_anchor(session_id, prefer_tier="HBM")
        if best_global is not None and best_global.prefix_len > hit_len:
            hit_len = min(best_global.prefix_len, prompt_tokens)
            hit_tier = best_global.tier

        use_restore, restore_tier = False, None
        if hit_len > 0 and hit_tier in ("DRAM", "NVME"):
            dec = self.cost_model.decide(hit_len, hit_tier)
            use_restore = dec.should_restore
            restore_tier = hit_tier if use_restore else None
            est_exec = (dec.t_restore_ms if use_restore else self.cost_model.estimate_prefill_ms(hit_len)) + \
                       self.cost_model.estimate_prefill_ms(max(0, prompt_tokens - hit_len))
        elif hit_len > 0 and hit_tier == "HBM":
            est_exec = self.cost_model.estimate_prefill_ms(max(0, prompt_tokens - hit_len)) + 2.0
        else:
            est_exec = self.cost_model.estimate_prefill_ms(prompt_tokens)

        if enable_admission:
            ok, reason = self.admission.check(est_exec, pw.queued_tokens * 0.08, pw.kv_pressure)
            if not ok:
                return RouteDecision(False, "SHED", None, None, hit_len, False, None, reason)

        dw = self._select_decode_for_pd(session_id)
        return RouteDecision(True, "PD", pw.worker_id, dw.worker_id, hit_len, use_restore, restore_tier,
                             "standard_pd_restore" if use_restore else "standard_pd_compute")

class OnlinePPD:
    def __init__(self,clock=None):
        from .online import DecodeLatency
        self.latency=DecodeLatency(clock)

    def decode_spare(self,inflight,probes,pressure,waiters):
        return inflight<5 and not probes and pressure<.8 and self.latency.get()<.031 and waiters>0

    def suffix_budget(self,ceiling,pressure,inflight):
        if pressure>=.85:return 0
        if self.latency.get()>=.045 or inflight>=16:return min(1056,ceiling)
        return ceiling

    @staticmethod
    def guarded_budget(budget,inflight,probes,pressure,tpot):
        if inflight or probes or pressure is None or tpot is None or not (0<=pressure<.85 and 0<=tpot<.042):return 0
        return max(0,min(1024,budget))

    @staticmethod
    def locally_serviceable(local,total,budget):
        return 0<local<total and 0<budget<=4096 and total-local<=budget and 4*local>=3*total
