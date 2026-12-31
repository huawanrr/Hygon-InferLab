"""RestoreVsRecomputeCostModel: Decides whether remote KV restore beats prefill recomputation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class RestoreDecision:
    should_restore: bool
    tier: str
    t_recompute_ms: float
    t_restore_ms: float
    net_saving_ms: float
    reason: str


class RestoreVsRecomputeCostModel:
    def __init__(
        self,
        bw_hbm_p2p_GBps: float = 150.0,
        bw_dram_GBps: float = 45.0,
        bw_nvme_GBps: float = 6.4,
        lookup_ms: Dict[str, float] | None = None,
        unpack_ms_per_gb: float = 1.2,
        kv_bytes_per_token: float = 38 * 1024,
        deltanet_state_bytes: float = 30 * 16 * 128 * 128 * 2,
        prefill_base_ms: float = 10.0,
        prefill_ms_per_1k_tok: float = 110.0,
        prefill_quad_ms_per_1k_sq: float = 1.8,
        safety_alpha: float = 1.15,
    ) -> None:
        self.tier_bw_GBps = {"HBM": bw_hbm_p2p_GBps, "DRAM": bw_dram_GBps, "NVME": bw_nvme_GBps}
        self.lookup_ms = lookup_ms or {"HBM": 0.1, "DRAM": 0.4, "NVME": 1.2}
        self.unpack_ms_per_gb = unpack_ms_per_gb
        self.kv_bytes_per_token = kv_bytes_per_token
        self.deltanet_state_bytes = deltanet_state_bytes
        self.prefill_base_ms = prefill_base_ms
        self.prefill_ms_per_1k_tok = prefill_ms_per_1k_tok
        self.prefill_quad_ms_per_1k_sq = prefill_quad_ms_per_1k_sq
        self.safety_alpha = safety_alpha
        self.in_flight_queue_bytes: Dict[str, int] = {"HBM": 0, "DRAM": 0, "NVME": 0}

    @classmethod
    def from_m0_results(cls, h2d_json=None, nvme_json=None, pd_json=None, **kwargs):
        bw_p2p, bw_dram, bw_nvme = 150.0, 45.0, 6.4
        if pd_json and "single_pair_8k" in pd_json:
            bw_p2p = float(pd_json["single_pair_8k"]["gs_triton"]["eff_GBps"])
        if h2d_json and "benchmarks" in h2d_json:
            for b in h2d_json["benchmarks"]:
                if b["config"] == "1GPU_0" and b["direction"] == "H2D":
                    bw_dram = float(b["aggregate_GBps"])
        if nvme_json and "benchmarks" in nvme_json:
            reads = [b["bandwidth_GBps"] for b in nvme_json["benchmarks"] if b["mode"] == "rand_read"]
            if reads:
                bw_nvme = max(float(x) for x in reads)
        return cls(bw_hbm_p2p_GBps=bw_p2p, bw_dram_GBps=bw_dram, bw_nvme_GBps=bw_nvme, **kwargs)

    def estimate_kv_bytes(self, hit_tokens: int, include_deltanet_state: bool = True) -> int:
        return int(hit_tokens * self.kv_bytes_per_token + (self.deltanet_state_bytes if include_deltanet_state else 0))

    def estimate_prefill_ms(self, tokens: int) -> float:
        if tokens <= 0:
            return 0.0
        k = tokens / 1000.0
        return self.prefill_base_ms + self.prefill_ms_per_1k_tok * k + self.prefill_quad_ms_per_1k_sq * (k * k)

    def estimate_restore_ms(self, kv_bytes: int, tier: str, queue_bytes: int | None = None) -> float:
        bw = max(self.tier_bw_GBps[tier], 0.1)
        q = self.in_flight_queue_bytes.get(tier, 0) if queue_bytes is None else queue_bytes
        return self.lookup_ms.get(tier, 0.5) + ((q + kv_bytes) / 1e9) / bw * 1000.0 + (kv_bytes / 1e9) * self.unpack_ms_per_gb

    def decide(self, hit_tokens: int, tier: str, include_deltanet_state: bool = True, queue_bytes: int | None = None) -> RestoreDecision:
        if hit_tokens <= 0 or tier not in self.tier_bw_GBps:
            return RestoreDecision(False, tier, 0.0, 0.0, 0.0, "no_cache_hit")
        kv_bytes = self.estimate_kv_bytes(hit_tokens, include_deltanet_state)
        t_rec = self.estimate_prefill_ms(hit_tokens)
        t_res = self.estimate_restore_ms(kv_bytes, tier, queue_bytes=queue_bytes)
        ok = t_rec > self.safety_alpha * t_res
        return RestoreDecision(ok, tier, round(t_rec, 3), round(t_res, 3), round(t_rec - t_res, 3),
                               "restore_faster" if ok else "recompute_cheaper_or_congested")

    def crossover_tokens(self, tier: str, queue_bytes: int = 0) -> int:
        for tok in range(256, 131072, 256):
            if self.decide(tok, tier, queue_bytes=queue_bytes).should_restore:
                return tok
        return 131072
