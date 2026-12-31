"""ActiveKVHintEngine: Translates Agent lifecycle signals & hybrid tags into KV hints."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .session_indexer import SessionPrefixIndexer


@dataclass
class BlockTag:
    layer_type: str        # "DeltaNet_State" | "QSA_KV" | "QSA_Indexer"
    prefix_len: int
    dist_to_end: int
    is_shared: bool = False


@dataclass
class KVHint:
    action: str            # "PIN" | "UNPIN" | "DEMOTE" | "PREFETCH" | "AUTO_REMOVE"
    session_id: str
    block_ids: List[str]
    target_tier: Optional[str] = None
    target_worker: Optional[str] = None
    reason: str = ""


class ActiveKVHintEngine:
    def __init__(
        self,
        indexer: SessionPrefixIndexer,
        pin_wait_max_s: float = 15.0,
        min_deltanet_spill_tokens: int = 2048,
        prefetch_bandwidth_budget_blocks: int = 64,
    ) -> None:
        self.indexer = indexer
        self.pin_wait_max_s = pin_wait_max_s
        self.min_deltanet_spill_tokens = min_deltanet_spill_tokens
        self.prefetch_bandwidth_budget_blocks = prefetch_bandwidth_budget_blocks
        self.hint_log: List[KVHint] = []

    def should_admit_to_ssd(self, tag: BlockTag) -> tuple[bool, str]:
        if tag.layer_type == "DeltaNet_State" and tag.prefix_len < self.min_deltanet_spill_tokens:
            return False, "short_deltanet_recompute_cheaper"
        if tag.layer_type == "DeltaNet_State" and tag.dist_to_end > 0:
            return False, "superseded_deltanet_state"
        return True, "admit"

    def on_tool_wait(self, session_id: str, est_wait_s: float) -> List[KVHint]:
        anchors = self.indexer.get_anchors(session_id)
        if not anchors:
            return []
        block_ids = list({a.frontier_block_id for a in anchors})
        if est_wait_s <= self.pin_wait_max_s:
            for bid in block_ids:
                node = self.indexer.blocks.get(bid)
                if node and not node.evicted:
                    node.pinned = True
            h = KVHint("PIN", session_id, block_ids, target_tier="HBM", reason=f"short_tool_wait_{est_wait_s:.1f}s")
        else:
            for bid in block_ids:
                node = self.indexer.blocks.get(bid)
                if node and not node.evicted:
                    node.pinned = False
            h = KVHint("DEMOTE", session_id, block_ids, target_tier="DRAM", reason=f"long_tool_wait_{est_wait_s:.1f}s")
        self.hint_log.append(h)
        return [h]

    def on_wakeup(self, session_id: str, target_worker: str) -> List[KVHint]:
        anchor = self.indexer.best_anchor(session_id, prefer_tier="DRAM")
        if anchor is None:
            return []
        chain = self.indexer.reconstruct_prefix(anchor.frontier_block_id)
        cold_blocks = [b.block_id for b in chain if b.tier in ("DRAM", "NVME")][: self.prefetch_bandwidth_budget_blocks]
        if not cold_blocks:
            return []
        h = KVHint("PREFETCH", session_id, cold_blocks, target_tier="HBM", target_worker=target_worker, reason="agent_wakeup")
        self.hint_log.append(h)
        return [h]

    def on_compaction(self, session_id: str, keep_prefix_tokens: int) -> List[KVHint]:
        removable = self.indexer.truncate_session_suffix(session_id, keep_prefix_tokens)
        immediate: List[str] = []
        deferred: List[str] = []
        for bid in removable:
            node = self.indexer.blocks.get(bid)
            if node is None:
                continue
            node.pinned = False
            if node.in_flight_reads > 0:
                node.pending_remove = True
                deferred.append(bid)
            else:
                node.evicted = True
                immediate.append(bid)
        hints: List[KVHint] = []
        if immediate:
            hints.append(KVHint("AUTO_REMOVE", session_id, immediate, reason="compaction_obsolete_suffix"))
        if deferred:
            hints.append(KVHint("UNPIN", session_id, deferred, reason="compaction_deferred_in_flight_read"))
        self.hint_log.extend(hints)
        return hints

    def on_close(self, session_id: str) -> List[KVHint]:
        return self.on_compaction(session_id, keep_prefix_tokens=-1)
