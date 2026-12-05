"""Batch-invariant and prefill-exact chunk-local GDN decode replay pool.

Under `--enable-deterministic-inference`, GDN prefill runs ``chunk_gated_delta_rule``
with ``CHUNK_SIZE = 64``. Standard token-by-token recurrent decode accumulates state
updates sequentially in FP32 and diverges from prefill's 64-token WY chunk scan.

This module stores the ``float32`` state at the latest completed 64-token chunk
boundary in ``MambaPool.temporal`` and keeps only the ``<= 64`` tail tokens
``(q, k, v, g, beta)`` in a per-slot buffer. Each decode step appends one token,
replays the single ``<= 64``-token chunk (padded with zeros to 64) via
``chunk_gated_delta_rule`` with static shapes (CUDA-Graph safe), and commits
the state back to ``MambaPool.temporal`` once the 64-token chunk completes.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.chunk import CHUNK_SIZE, chunk_gated_delta_rule
from sglang.kernels.ops.attention.fla.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)


@triton.jit
def _write_decode_token_kernel(
    q_src,
    k_src,
    v_src,
    g_src,
    beta_src,
    q_dst,
    k_dst,
    v_dst,
    g_dst,
    beta_dst,
    slots_ptr,
    chunk_len_ptr,
    layer_idx: tl.constexpr,
    num_slots: tl.constexpr,
    NK: tl.constexpr,
    NV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_QK: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_NV: tl.constexpr,
):
    b = tl.program_id(0)
    slot = tl.load(slots_ptr + b).to(tl.int64)
    if slot <= 0:
        return
    pos = tl.load(chunk_len_ptr + layer_idx * num_slots + slot).to(tl.int64)
    base_slot = (layer_idx * num_slots + slot) * CHUNK + pos

    offs_qk = tl.arange(0, BLOCK_QK)
    m_qk = offs_qk < NK * K
    qk_val = tl.load(q_src + b * NK * K + offs_qk, mask=m_qk, other=0.0)
    tl.store(q_dst + base_slot * NK * K + offs_qk, qk_val, mask=m_qk)
    k_val = tl.load(k_src + b * NK * K + offs_qk, mask=m_qk, other=0.0)
    tl.store(k_dst + base_slot * NK * K + offs_qk, k_val, mask=m_qk)

    offs_v = tl.arange(0, BLOCK_V)
    m_v = offs_v < NV * V
    v_val = tl.load(v_src + b * NV * V + offs_v, mask=m_v, other=0.0)
    tl.store(v_dst + base_slot * NV * V + offs_v, v_val, mask=m_v)

    offs_nv = tl.arange(0, BLOCK_NV)
    m_nv = offs_nv < NV
    g_val = tl.load(g_src + b * NV + offs_nv, mask=m_nv, other=0.0)
    tl.store(g_dst + base_slot * NV + offs_nv, g_val, mask=m_nv)
    beta_val = tl.load(beta_src + b * NV + offs_nv, mask=m_nv, other=0.0)
    tl.store(beta_dst + base_slot * NV + offs_nv, beta_val, mask=m_nv)


@triton.jit
def _gather_chunk_out_kernel(
    o_pad_ptr,
    out_ptr,
    slots_ptr,
    chunk_len_ptr,
    layer_idx: tl.constexpr,
    num_slots: tl.constexpr,
    NV: tl.constexpr,
    V: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0)
    slot = tl.load(slots_ptr + b).to(tl.int64)
    safe_slot = tl.maximum(slot, 0)
    pos = tl.load(
        chunk_len_ptr + layer_idx * num_slots + safe_slot,
        mask=slot > 0,
        other=0,
    ).to(tl.int64)
    src_base = (b * CHUNK + pos) * NV * V
    dst_base = b * NV * V
    offs = tl.arange(0, BLOCK_V)
    m = offs < NV * V
    val = tl.load(o_pad_ptr + src_base + offs, mask=m, other=0.0)
    tl.store(out_ptr + dst_base + offs, val, mask=m)


@triton.jit
def _commit_decode_chunk_kernel(
    ssm_tmp_ptr,
    ssm_states_ptr,
    ssm_stride_slot,
    q_dst,
    k_dst,
    v_dst,
    g_dst,
    beta_dst,
    slots_ptr,
    chunk_len_ptr,
    layer_idx: tl.constexpr,
    num_slots: tl.constexpr,
    NK: tl.constexpr,
    NV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_QK: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_NV: tl.constexpr,
):
    b = tl.program_id(0)
    slot = tl.load(slots_ptr + b).to(tl.int64)
    if slot <= 0:
        return
    len_ptr = chunk_len_ptr + layer_idx * num_slots + slot
    pos = tl.load(len_ptr)
    if pos == CHUNK - 1:
        # Chunk of 64 complete: commit fp32 end state and clear chunk buffer.
        state_elems = NV * V * K
        src_s = ssm_tmp_ptr + b * state_elems
        dst_s = ssm_states_ptr + slot * ssm_stride_slot
        BLOCK: tl.constexpr = 1024
        for s_off in range(0, state_elems, BLOCK):
            offs = s_off + tl.arange(0, BLOCK)
            mask = offs < state_elems
            val = tl.load(src_s + offs, mask=mask)
            tl.store(dst_s + offs, val, mask=mask)

        slot_base = (layer_idx * num_slots + slot) * CHUNK
        z_qk = tl.zeros([BLOCK_QK], dtype=q_dst.dtype.element_ty)
        z_v = tl.zeros([BLOCK_V], dtype=v_dst.dtype.element_ty)
        z_g = tl.zeros([BLOCK_NV], dtype=g_dst.dtype.element_ty)
        z_b = tl.zeros([BLOCK_NV], dtype=beta_dst.dtype.element_ty)
        offs_qk = tl.arange(0, BLOCK_QK)
        offs_v = tl.arange(0, BLOCK_V)
        offs_nv = tl.arange(0, BLOCK_NV)
        m_qk = offs_qk < NK * K
        m_v = offs_v < NV * V
        m_nv = offs_nv < NV
        for c in range(CHUNK):
            row = slot_base + c
            tl.store(q_dst + row * NK * K + offs_qk, z_qk, mask=m_qk)
            tl.store(k_dst + row * NK * K + offs_qk, z_qk, mask=m_qk)
            tl.store(v_dst + row * NV * V + offs_v, z_v, mask=m_v)
            tl.store(g_dst + row * NV + offs_nv, z_g, mask=m_nv)
            tl.store(beta_dst + row * NV + offs_nv, z_b, mask=m_nv)
        tl.store(len_ptr, 0)
    else:
        tl.store(len_ptr, pos + 1)


class GDNChunkReplayPool:
    """Slot-indexed chunk-local replay pool registered on ``MambaPool``."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_slots: int,
        layer_map: Dict[int, int],
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
        max_decode_bs: int = 512,
    ) -> None:
        self.num_layers = num_layers
        self.num_slots = num_slots
        self.layer_map = dict(layer_map)
        self.nk = num_k_heads
        self.nv = num_v_heads
        self.k_dim = head_k_dim
        self.v_dim = head_v_dim
        self.dtype = dtype
        self.device = device
        self.chunk_size = CHUNK_SIZE

        self.chunk_q = torch.zeros(
            (num_layers, num_slots, CHUNK_SIZE, num_k_heads, head_k_dim),
            dtype=dtype,
            device=device,
        )
        self.chunk_k = torch.zeros(
            (num_layers, num_slots, CHUNK_SIZE, num_k_heads, head_k_dim),
            dtype=dtype,
            device=device,
        )
        self.chunk_v = torch.zeros(
            (num_layers, num_slots, CHUNK_SIZE, num_v_heads, head_v_dim),
            dtype=dtype,
            device=device,
        )
        self.chunk_g = torch.zeros(
            (num_layers, num_slots, CHUNK_SIZE, num_v_heads),
            dtype=torch.float32,
            device=device,
        )
        self.chunk_beta = torch.zeros(
            (num_layers, num_slots, CHUNK_SIZE, num_v_heads),
            dtype=torch.float32,
            device=device,
        )
        self.chunk_len = torch.zeros(
            (num_layers, num_slots),
            dtype=torch.int32,
            device=device,
        )

        # Pre-allocated static index tables for CUDA Graph capture/replay.
        cap = max(max_decode_bs, num_slots)
        self._static_cu_64 = (
            torch.arange(0, cap + 1, dtype=torch.int64, device=device) * CHUNK_SIZE
        )
        self._static_chunk_indices = prepare_chunk_indices(
            self._static_cu_64, CHUNK_SIZE
        )
        self._static_chunk_offsets = prepare_chunk_offsets(
            self._static_cu_64, CHUNK_SIZE
        )
        self._static_arange = torch.arange(cap, dtype=torch.int32, device=device)

    # ---- SlotIndexedState protocol ----
    def reset_slots(self, indices: torch.Tensor) -> None:
        idx = indices.to(torch.long)
        self.chunk_len[:, idx] = 0
        self.chunk_q[:, idx] = 0
        self.chunk_k[:, idx] = 0
        self.chunk_v[:, idx] = 0
        self.chunk_g[:, idx] = 0
        self.chunk_beta[:, idx] = 0

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None:
        src = src_index.to(torch.long)
        dst = dst_index.to(torch.long)
        self.chunk_len[:, dst] = self.chunk_len[:, src]
        self.chunk_q[:, dst] = self.chunk_q[:, src]
        self.chunk_k[:, dst] = self.chunk_k[:, src]
        self.chunk_v[:, dst] = self.chunk_v[:, src]
        self.chunk_g[:, dst] = self.chunk_g[:, src]
        self.chunk_beta[:, dst] = self.chunk_beta[:, src]

    def get_cpu_slots(self, indices: torch.Tensor):
        idx = indices.to(torch.long)
        return (
            self.chunk_len[:, idx].to("cpu", non_blocking=True),
            self.chunk_q[:, idx].to("cpu", non_blocking=True),
            self.chunk_k[:, idx].to("cpu", non_blocking=True),
            self.chunk_v[:, idx].to("cpu", non_blocking=True),
            self.chunk_g[:, idx].to("cpu", non_blocking=True),
            self.chunk_beta[:, idx].to("cpu", non_blocking=True),
        )

    def load_cpu_slots(self, data, indices: torch.Tensor) -> None:
        idx = indices.to(torch.long)
        cl, cq, ck, cv, cg, cb = data
        self.chunk_len[:, idx] = cl.to(self.device, non_blocking=True)
        self.chunk_q[:, idx] = cq.to(self.device, non_blocking=True)
        self.chunk_k[:, idx] = ck.to(self.device, non_blocking=True)
        self.chunk_v[:, idx] = cv.to(self.device, non_blocking=True)
        self.chunk_g[:, idx] = cg.to(self.device, non_blocking=True)
        self.chunk_beta[:, idx] = cb.to(self.device, non_blocking=True)

    def iter_transfer_state_entries(self):
        return iter(())

    # ---- Extend & Decode integration ----
    def prepare_extend_boundary_capture(
        self,
        *,
        seq_lens_cpu: Optional[List[int]],
        query_start_loc: torch.Tensor,
        ssm_states: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], List[int]]:
        if seq_lens_cpu is None:
            seq_lens_cpu = (
                (query_start_loc[1:] - query_start_loc[:-1]).detach().cpu().tolist()
            )
        if not seq_lens_cpu or all(L % CHUNK_SIZE == 0 for L in seq_lens_cpu):
            return None, None, seq_lens_cpu
        n_seqs = len(seq_lens_cpu)
        h_boundary = torch.empty(
            (n_seqs, *ssm_states.shape[1:]),
            dtype=torch.float32,
            device=ssm_states.device,
        )
        track_chunk_idx = torch.tensor(
            [L // CHUNK_SIZE for L in seq_lens_cpu],
            dtype=torch.int32,
            device=ssm_states.device,
        )
        return h_boundary, track_chunk_idx, seq_lens_cpu

    def record_extend(
        self,
        *,
        layer_id: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens_cpu: List[int],
        h_boundary: Optional[torch.Tensor],
    ) -> None:
        layer_idx = self.layer_map[layer_id]
        starts = query_start_loc[:-1].detach().cpu().tolist()
        slots = cache_indices.detach().cpu().tolist()
        for i, (L, start, slot) in enumerate(zip(seq_lens_cpu, starts, slots)):
            if slot <= 0 or L <= 0:
                continue
            rem = L % CHUNK_SIZE
            if rem == 0:
                self.chunk_len[layer_idx, slot] = 0
                self.chunk_q[layer_idx, slot].zero_()
                self.chunk_k[layer_idx, slot].zero_()
                self.chunk_v[layer_idx, slot].zero_()
                self.chunk_g[layer_idx, slot].zero_()
                self.chunk_beta[layer_idx, slot].zero_()
            else:
                assert h_boundary is not None
                ssm_states[slot].copy_(h_boundary[i].to(ssm_states.dtype))
                tail_start = start + (L - rem)
                tail_end = start + L
                self.chunk_q[layer_idx, slot].zero_()
                self.chunk_k[layer_idx, slot].zero_()
                self.chunk_v[layer_idx, slot].zero_()
                self.chunk_g[layer_idx, slot].zero_()
                self.chunk_beta[layer_idx, slot].zero_()
                self.chunk_q[layer_idx, slot, :rem].copy_(q[0, tail_start:tail_end])
                self.chunk_k[layer_idx, slot, :rem].copy_(k[0, tail_start:tail_end])
                self.chunk_v[layer_idx, slot, :rem].copy_(v[0, tail_start:tail_end])
                self.chunk_g[layer_idx, slot, :rem].copy_(g[0, tail_start:tail_end])
                self.chunk_beta[layer_idx, slot, :rem].copy_(beta[0, tail_start:tail_end])
                self.chunk_len[layer_idx, slot] = rem

    def decode_step(
        self,
        *,
        layer_id: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        layer_idx = self.layer_map[layer_id]
        bs = q.shape[1]
        slots = cache_indices.to(torch.int32).clamp(min=0)

        b_qk = triton.next_power_of_2(self.nk * self.k_dim)
        b_v = triton.next_power_of_2(self.nv * self.v_dim)
        b_nv = triton.next_power_of_2(self.nv)

        _write_decode_token_kernel[(bs,)](
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            g.contiguous(),
            beta.contiguous(),
            self.chunk_q,
            self.chunk_k,
            self.chunk_v,
            self.chunk_g,
            self.chunk_beta,
            slots,
            self.chunk_len,
            layer_idx=layer_idx,
            num_slots=self.num_slots,
            NK=self.nk,
            NV=self.nv,
            K=self.k_dim,
            V=self.v_dim,
            CHUNK=CHUNK_SIZE,
            BLOCK_QK=b_qk,
            BLOCK_V=b_v,
            BLOCK_NV=b_nv,
        )

        slots_l = slots.to(torch.long)
        q_pad = self.chunk_q[layer_idx, slots_l].reshape(1, bs * CHUNK_SIZE, self.nk, self.k_dim)
        k_pad = self.chunk_k[layer_idx, slots_l].reshape(1, bs * CHUNK_SIZE, self.nk, self.k_dim)
        v_pad = self.chunk_v[layer_idx, slots_l].reshape(1, bs * CHUNK_SIZE, self.nv, self.v_dim)
        g_pad = self.chunk_g[layer_idx, slots_l].reshape(1, bs * CHUNK_SIZE, self.nv)
        b_pad = self.chunk_beta[layer_idx, slots_l].reshape(1, bs * CHUNK_SIZE, self.nv)

        ssm_tmp = ssm_states[slots_l].contiguous()
        o_pad, _, _ = chunk_gated_delta_rule(
            q=q_pad,
            k=k_pad,
            v=v_pad,
            g=g_pad,
            beta=b_pad,
            scale=scale,
            initial_state=ssm_tmp,
            initial_state_indices=self._static_arange[:bs],
            cu_seqlens=self._static_cu_64[: bs + 1],
            chunk_indices=self._static_chunk_indices[:bs],
            chunk_offsets=self._static_chunk_offsets[: bs + 1],
            head_first=False,
            use_qk_l2norm_in_kernel=True,
            inplace_update=True,
        )

        out = torch.empty((1, bs, self.nv, self.v_dim), dtype=q.dtype, device=q.device)
        _gather_chunk_out_kernel[(bs,)](
            o_pad.contiguous(),
            out,
            slots,
            self.chunk_len,
            layer_idx=layer_idx,
            num_slots=self.num_slots,
            NV=self.nv,
            V=self.v_dim,
            CHUNK=CHUNK_SIZE,
            BLOCK_V=b_v,
        )

        _commit_decode_chunk_kernel[(bs,)](
            ssm_tmp,
            ssm_states,
            ssm_states.stride(0),
            self.chunk_q,
            self.chunk_k,
            self.chunk_v,
            self.chunk_g,
            self.chunk_beta,
            slots,
            self.chunk_len,
            layer_idx=layer_idx,
            num_slots=self.num_slots,
            NK=self.nk,
            NV=self.nv,
            K=self.k_dim,
            V=self.v_dim,
            CHUNK=CHUNK_SIZE,
            BLOCK_QK=b_qk,
            BLOCK_V=b_v,
            BLOCK_NV=b_nv,
        )
        return out
