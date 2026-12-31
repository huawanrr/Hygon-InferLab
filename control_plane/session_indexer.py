"""SessionPrefixIndexer: Radix/Block-parent prefix tracking with reverse eviction index."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class BlockNode:
    block_id: str
    parent_id: Optional[str]
    prefix_len: int
    tier: str                 # "HBM" | "DRAM" | "NVME"
    worker_id: str
    layer_type: str = "QSA_KV"  # "QSA_KV" | "DeltaNet_State"
    deltanet_ckpt_id: Optional[str] = None
    refcount: int = 0
    in_flight_reads: int = 0
    pinned: bool = False
    evicted: bool = False
    pending_remove: bool = False


@dataclass
class SessionAnchor:
    worker_id: str
    tier: str
    frontier_block_id: str
    prefix_len: int
    deltanet_ckpt_id: Optional[str] = None


class SessionPrefixIndexer:
    def __init__(self) -> None:
        self.blocks: Dict[str, BlockNode] = {}
        self.sessions: Dict[str, Dict[Tuple[str, str], SessionAnchor]] = {}
        self.block_to_sessions: Dict[str, Set[str]] = {}
        self.shared_blocks: Set[str] = set()

    def register_block(
        self,
        block_id: str,
        parent_id: Optional[str],
        prefix_len: int,
        tier: str,
        worker_id: str,
        layer_type: str = "QSA_KV",
        deltanet_ckpt_id: Optional[str] = None,
        is_shared: bool = False,
    ) -> BlockNode:
        node = self.blocks.get(block_id)
        if node is None:
            node = BlockNode(
                block_id=block_id,
                parent_id=parent_id,
                prefix_len=prefix_len,
                tier=tier,
                worker_id=worker_id,
                layer_type=layer_type,
                deltanet_ckpt_id=deltanet_ckpt_id,
            )
            self.blocks[block_id] = node
            self.block_to_sessions.setdefault(block_id, set())
        else:
            node.tier = tier
            node.worker_id = worker_id
            node.evicted = False
            node.pending_remove = False
            if deltanet_ckpt_id is not None:
                node.deltanet_ckpt_id = deltanet_ckpt_id
        if is_shared:
            self.shared_blocks.add(block_id)
        return node

    def _lineage(self, block_id: str) -> List[str]:
        chain: List[str] = []
        cur: Optional[str] = block_id
        seen: Set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            node = self.blocks.get(cur)
            if node is None:
                break
            chain.append(cur)
            cur = node.parent_id
        return chain

    def reconstruct_prefix(self, block_id: str) -> List[BlockNode]:
        ids = list(reversed(self._lineage(block_id)))
        return [self.blocks[b] for b in ids if b in self.blocks and not self.blocks[b].evicted]

    def bind_session_frontier(
        self,
        session_id: str,
        worker_id: str,
        tier: str,
        frontier_block_id: str,
    ) -> Optional[SessionAnchor]:
        node = self.blocks.get(frontier_block_id)
        if node is None or node.evicted or node.pending_remove:
            return None
        key = (worker_id, tier)
        sess_map = self.sessions.setdefault(session_id, {})
        old_anchor = sess_map.get(key)
        new_set = set(self._lineage(frontier_block_id))
        old_set = set(self._lineage(old_anchor.frontier_block_id)) if old_anchor else set()
        anchor = SessionAnchor(worker_id, tier, frontier_block_id, node.prefix_len, node.deltanet_ckpt_id)
        sess_map[key] = anchor
        for bid in old_set - new_set:
            self._dec_ref(session_id, bid)
        for bid in new_set - old_set:
            self._inc_ref(session_id, bid)
        return anchor

    def _inc_ref(self, session_id: str, block_id: str) -> None:
        node = self.blocks.get(block_id)
        if node is None:
            return
        node.refcount += 1
        self.block_to_sessions.setdefault(block_id, set()).add(session_id)

    def _dec_ref(self, session_id: str, block_id: str) -> None:
        node = self.blocks.get(block_id)
        if node is None:
            return
        node.refcount = max(0, node.refcount - 1)
        still_used = any(
            block_id in self._lineage(a.frontier_block_id)
            for a in self.sessions.get(session_id, {}).values()
        )
        if not still_used:
            self.block_to_sessions.get(block_id, set()).discard(session_id)

    def get_anchors(self, session_id: str) -> List[SessionAnchor]:
        return list(self.sessions.get(session_id, {}).values())

    def best_anchor(self, session_id: str, prefer_tier: str = "HBM") -> Optional[SessionAnchor]:
        tier_rank = {"HBM": 3, "DRAM": 2, "NVME": 1}
        anchors = self.get_anchors(session_id)
        if not anchors:
            return None
        return max(anchors, key=lambda a: (a.prefix_len, 1 if a.tier == prefer_tier else 0, tier_rank.get(a.tier, 0)))

    def on_block_evicted(self, block_id: str) -> List[str]:
        node = self.blocks.get(block_id)
        if node is None:
            return []
        node.evicted = True
        affected = sorted(self.block_to_sessions.get(block_id, set()))
        for sid in affected:
            dropped = set()
            sess_map = self.sessions.get(sid, {})
            for key in list(sess_map.keys()):
                anchor = sess_map[key]
                chain = self._lineage(anchor.frontier_block_id)
                if block_id in chain:
                    idx = chain.index(block_id)
                    new_frontier = None
                    for cand_id in chain[idx + 1:]:
                        cand = self.blocks.get(cand_id)
                        if cand is not None and not cand.evicted:
                            new_frontier = cand
                            break
                    for dropped_id in chain[: idx + 1]:
                        dropped.add(dropped_id)
                        dn = self.blocks.get(dropped_id)
                        if dn is not None:
                            dn.refcount = max(0, dn.refcount - 1)
                    if new_frontier is not None:
                        sess_map[key] = SessionAnchor(
                            anchor.worker_id, new_frontier.tier, new_frontier.block_id,
                            new_frontier.prefix_len, new_frontier.deltanet_ckpt_id
                        )
                    else:
                        del sess_map[key]
            if not sess_map:
                self.sessions.pop(sid, None)
            retained = {bid for a in sess_map.values() for bid in self._lineage(a.frontier_block_id)}
            for bid in dropped - retained:
                self.block_to_sessions[bid].discard(sid)
        self.block_to_sessions[block_id] = set()
        return affected

    def truncate_session_suffix(self, session_id: str, keep_prefix_len: int) -> List[str]:
        sess_map = self.sessions.get(session_id, {})
        to_remove: List[str] = []
        seen: Set[str] = set()
        for key in list(sess_map.keys()):
            anchor = sess_map[key]
            chain = self._lineage(anchor.frontier_block_id)
            keep_node: Optional[BlockNode] = None
            dropped_ids: List[str] = []
            for bid in chain:
                b = self.blocks.get(bid)
                if b is None:
                    continue
                if b.prefix_len <= keep_prefix_len and not b.evicted:
                    keep_node = b
                    break
                dropped_ids.append(bid)
            if keep_node is not None:
                sess_map[key] = SessionAnchor(
                    anchor.worker_id, keep_node.tier, keep_node.block_id,
                    keep_node.prefix_len, keep_node.deltanet_ckpt_id
                )
            else:
                del sess_map[key]
            for bid in dropped_ids:
                b = self.blocks.get(bid)
                if b is None:
                    continue
                b.refcount = max(0, b.refcount - 1)
                self.block_to_sessions.get(bid, set()).discard(session_id)
                if bid not in seen and b.refcount == 0 and bid not in self.shared_blocks:
                    seen.add(bid)
                    to_remove.append(bid)
        if not sess_map:
            self.sessions.pop(session_id, None)
        return to_remove

    def close_session(self, session_id: str) -> List[str]:
        return self.truncate_session_suffix(session_id, keep_prefix_len=-1)

    def reserve_read(self, block_id: str) -> bool:
        node = self.blocks.get(block_id)
        if node is None or node.evicted or node.pending_remove:
            return False
        node.in_flight_reads += 1
        return True

    def release_read(self, block_id: str) -> bool:
        node = self.blocks.get(block_id)
        if node is None or not node.in_flight_reads:
            return False
        node.in_flight_reads -= 1
        if node.pending_remove and node.in_flight_reads == 0 and node.refcount == 0:
            node.pending_remove = False
            node.evicted = True
            return True
        return False
