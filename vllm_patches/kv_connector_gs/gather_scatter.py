#!/usr/bin/env python3
"""GPU-side Gather/Scatter large-packet KV pack/unpack for Qwen4-35B-A3B hybrid caches."""
from __future__ import annotations

from dataclasses import dataclass
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


@dataclass
class Qwen4HybridCacheLayout:
    num_qsa_layers: int = 10
    num_deltanet_layers: int = 30
    block_size: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    dn_heads: int = 16
    dn_dk: int = 128
    dn_dv: int = 128
    dtype: torch.dtype = torch.bfloat16

    @property
    def qsa_block_numel(self) -> int:
        return 2 * self.block_size * self.num_kv_heads * self.head_dim

    @property
    def dn_state_numel(self) -> int:
        return self.dn_heads * self.dn_dk * self.dn_dv

    def total_transfer_numel(self, num_blocks: int, num_slots: int = 1) -> int:
        return (
            self.num_qsa_layers * num_blocks * self.qsa_block_numel
            + self.num_deltanet_layers * num_slots * self.dn_state_numel
        )

    def total_transfer_bytes(self, num_blocks: int, num_slots: int = 1) -> int:
        elem_bytes = torch.tensor([], dtype=self.dtype).element_size()
        return self.total_transfer_numel(num_blocks, num_slots) * elem_bytes


if HAS_TRITON:
    @triton.jit
    def _gather_all_layers_flat_kernel(
        src_pool_ptr,
        block_ids_ptr,
        dst_buf_ptr,
        num_pool_blocks: tl.constexpr,
        num_sel_blocks,
        block_numel: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        pid_l = tl.program_id(2).to(tl.int64)
        src_bid = tl.load(block_ids_ptr + pid_b).to(tl.int64)
        n_sel = tl.full([], num_sel_blocks, tl.int64)
        n_pool = tl.full([], num_pool_blocks, tl.int64)
        b_numel = tl.full([], block_numel, tl.int64)
        offs = pid_c * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < b_numel
        src_idx = (pid_l * n_pool + src_bid) * b_numel + offs
        dst_idx = (pid_l * n_sel + pid_b) * b_numel + offs
        vals = tl.load(src_pool_ptr + src_idx, mask=mask)
        tl.store(dst_buf_ptr + dst_idx, vals, mask=mask)

    @triton.jit
    def _scatter_all_layers_flat_kernel(
        src_buf_ptr,
        block_ids_ptr,
        dst_pool_ptr,
        num_pool_blocks: tl.constexpr,
        num_sel_blocks,
        block_numel: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        pid_l = tl.program_id(2).to(tl.int64)
        dst_bid = tl.load(block_ids_ptr + pid_b).to(tl.int64)
        n_sel = tl.full([], num_sel_blocks, tl.int64)
        n_pool = tl.full([], num_pool_blocks, tl.int64)
        b_numel = tl.full([], block_numel, tl.int64)
        offs = pid_c * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < b_numel
        src_idx = (pid_l * n_sel + pid_b) * b_numel + offs
        dst_idx = (pid_l * n_pool + dst_bid) * b_numel + offs
        vals = tl.load(src_buf_ptr + src_idx, mask=mask)
        tl.store(dst_pool_ptr + dst_idx, vals, mask=mask)


def pack_hybrid_kv_triton(
    qsa_pool: torch.Tensor,
    dn_pool: torch.Tensor,
    qsa_block_ids: torch.Tensor,
    dn_slot_ids: torch.Tensor,
    send_buf: torch.Tensor,
    block_size_t: int = 1024,
) -> torch.Tensor:
    L_qsa, total_blocks, qsa_bnumel = qsa_pool.shape
    L_dn, total_slots, dn_snumel = dn_pool.shape
    n_b = qsa_block_ids.numel()
    n_s = dn_slot_ids.numel()
    qsa_total = L_qsa * n_b * qsa_bnumel
    dn_total = L_dn * n_s * dn_snumel

    if HAS_TRITON and qsa_pool.is_cuda:
        with torch.cuda.device(qsa_pool.device):
            grid_qsa = (triton.cdiv(qsa_bnumel, block_size_t), n_b, L_qsa)
            _gather_all_layers_flat_kernel[grid_qsa](
                qsa_pool, qsa_block_ids, send_buf[:qsa_total],
                total_blocks, n_b, qsa_bnumel, block_size_t, num_warps=4
            )
            grid_dn = (triton.cdiv(dn_snumel, block_size_t), n_s, L_dn)
            _gather_all_layers_flat_kernel[grid_dn](
                dn_pool, dn_slot_ids, send_buf[qsa_total:qsa_total + dn_total],
                total_slots, n_s, dn_snumel, block_size_t, num_warps=4
            )
    else:
        torch.index_select(qsa_pool, 1, qsa_block_ids, out=send_buf[:qsa_total].view(L_qsa, n_b, qsa_bnumel))
        torch.index_select(dn_pool, 1, dn_slot_ids, out=send_buf[qsa_total:qsa_total + dn_total].view(L_dn, n_s, dn_snumel))
    return send_buf


def unpack_hybrid_kv_triton(
    recv_buf: torch.Tensor,
    qsa_pool: torch.Tensor,
    dn_pool: torch.Tensor,
    qsa_block_ids: torch.Tensor,
    dn_slot_ids: torch.Tensor,
    block_size_t: int = 1024,
) -> None:
    L_qsa, total_blocks, qsa_bnumel = qsa_pool.shape
    L_dn, total_slots, dn_snumel = dn_pool.shape
    n_b = qsa_block_ids.numel()
    n_s = dn_slot_ids.numel()
    qsa_total = L_qsa * n_b * qsa_bnumel
    dn_total = L_dn * n_s * dn_snumel

    if HAS_TRITON and qsa_pool.is_cuda:
        with torch.cuda.device(qsa_pool.device):
            grid_qsa = (triton.cdiv(qsa_bnumel, block_size_t), n_b, L_qsa)
            _scatter_all_layers_flat_kernel[grid_qsa](
                recv_buf[:qsa_total], qsa_block_ids, qsa_pool,
                total_blocks, n_b, qsa_bnumel, block_size_t, num_warps=4
            )
            grid_dn = (triton.cdiv(dn_snumel, block_size_t), n_s, L_dn)
            _scatter_all_layers_flat_kernel[grid_dn](
                recv_buf[qsa_total:qsa_total + dn_total], dn_slot_ids, dn_pool,
                total_slots, n_s, dn_snumel, block_size_t, num_warps=4
            )
    else:
        qsa_pool.index_copy_(1, qsa_block_ids, recv_buf[:qsa_total].view(L_qsa, n_b, qsa_bnumel))
        dn_pool.index_copy_(1, dn_slot_ids, recv_buf[qsa_total:qsa_total + dn_total].view(L_dn, n_s, dn_snumel))


def pack_hybrid_kv_torch(qsa_pool, dn_pool, qsa_block_ids, dn_slot_ids, send_buf):
    L_qsa, _, qsa_bnumel = qsa_pool.shape
    L_dn, _, dn_snumel = dn_pool.shape
    n_b = qsa_block_ids.numel()
    n_s = dn_slot_ids.numel()
    qsa_total = L_qsa * n_b * qsa_bnumel
    dn_total = L_dn * n_s * dn_snumel
    with torch.cuda.device(qsa_pool.device):
        torch.index_select(qsa_pool, 1, qsa_block_ids, out=send_buf[:qsa_total].view(L_qsa, n_b, qsa_bnumel))
        torch.index_select(dn_pool, 1, dn_slot_ids, out=send_buf[qsa_total:qsa_total + dn_total].view(L_dn, n_s, dn_snumel))
    return send_buf


def unpack_hybrid_kv_torch(recv_buf, qsa_pool, dn_pool, qsa_block_ids, dn_slot_ids):
    L_qsa, _, qsa_bnumel = qsa_pool.shape
    L_dn, _, dn_snumel = dn_pool.shape
    n_b = qsa_block_ids.numel()
    n_s = dn_slot_ids.numel()
    qsa_total = L_qsa * n_b * qsa_bnumel
    dn_total = L_dn * n_s * dn_snumel
    with torch.cuda.device(qsa_pool.device):
        qsa_pool.index_copy_(1, qsa_block_ids, recv_buf[:qsa_total].view(L_qsa, n_b, qsa_bnumel))
        dn_pool.index_copy_(1, dn_slot_ids, recv_buf[qsa_total:qsa_total + dn_total].view(L_dn, n_s, dn_snumel))


def chunk_copy_p2p(dst_buf: torch.Tensor, src_buf: torch.Tensor, chunk_bytes: int = 8 * 1024 * 1024) -> int:
    elem_bytes = src_buf.element_size()
    chunk_elems = max(1, chunk_bytes // elem_bytes)
    n = src_buf.numel()
    pkts = 0
    with torch.cuda.device(dst_buf.device):
        for start in range(0, n, chunk_elems):
            end = min(start + chunk_elems, n)
            dst_buf[start:end].copy_(src_buf[start:end], non_blocking=True)
            pkts += 1
    return pkts
