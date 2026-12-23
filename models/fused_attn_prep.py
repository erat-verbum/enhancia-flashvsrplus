"""Fused round-preserving Q/K RMSNorm + 3D RoPE + window partition."""

from __future__ import annotations

import torch

from .embeddings import _rope_rotation

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional inference-only CUDA path
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _norm_rope_partition_kernel_tokens(
        x_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        total_tokens,
        D: tl.constexpr,
        H_TOK: tl.constexpr,
        W_TOK: tl.constexpr,
        F_TOK: tl.constexpr,
        WF: tl.constexpr,
        WH: tl.constexpr,
        WW: tl.constexpr,
        HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        PAIRS: tl.constexpr,
        TOTAL_PAIRS: tl.constexpr,
        eps,
        BLOCK_P: tl.constexpr,
        D_PAD: tl.constexpr,
    ):
        row = tl.program_id(0)
        batch = row // total_tokens
        s = row - batch * total_tokens
        hw = H_TOK * W_TOK
        f = s // hw
        rem = s - f * hw
        h = rem // W_TOK
        w = rem - h * W_TOK
        NF: tl.constexpr = F_TOK // WF
        NH: tl.constexpr = H_TOK // WH
        NW: tl.constexpr = W_TOK // WW
        block_id = ((f // WF) * NH + (h // WH)) * NW + (w // WW)
        token_in = ((f % WF) * WH + (h % WH)) * WW + (w % WW)
        BLOCKS: tl.constexpr = NF * NH * NW
        BLOCK_TOKENS: tl.constexpr = WF * WH * WW

        x_row = x_ptr + row * D
        offs_full = tl.arange(0, D_PAD)
        full_mask = offs_full < D
        xf = tl.load(x_row + offs_full, mask=full_mask, other=0.0).to(tl.float32)
        variance = tl.sum(xf * xf, axis=0) / D
        rstd = tl.rsqrt(variance + eps)
        offs_pg = tl.arange(0, BLOCK_P)
        mask = offs_pg < TOTAL_PAIRS
        ce = 2 * offs_pg
        co = ce + 1
        xe = tl.load(x_row + ce, mask=mask, other=0.0).to(tl.float32)
        xo = tl.load(x_row + co, mask=mask, other=0.0).to(tl.float32)
        we = tl.load(w_ptr + ce, mask=mask, other=0.0).to(tl.float32)
        wo = tl.load(w_ptr + co, mask=mask, other=0.0).to(tl.float32)
        # Match PyTorch RMSNorm: round normalized value to BF16, then multiply
        # by the learned weight and round the product to BF16.
        ne = (xe * rstd).to(tl.bfloat16).to(tl.float32)
        no = (xo * rstd).to(tl.bfloat16).to(tl.float32)
        ne = (ne * we).to(tl.bfloat16).to(tl.float32)
        no = (no * wo).to(tl.bfloat16).to(tl.float32)

        pair = offs_pg % PAIRS
        cs_idx = s * PAIRS + pair
        c = tl.load(cos_ptr + cs_idx, mask=mask, other=1.0)
        sn = tl.load(sin_ptr + cs_idx, mask=mask, other=0.0)
        r0 = ne * c - no * sn
        r1 = no * c + ne * sn

        head = offs_pg // PAIRS
        d0 = 2 * pair
        out_idx = (
            ((batch * HEADS + head) * BLOCKS + block_id)
            * (BLOCK_TOKENS * HEAD_DIM)
            + token_in * HEAD_DIM
            + d0
        )
        tl.store(out_ptr + out_idx, r0.to(tl.bfloat16), mask=mask)
        tl.store(out_ptr + out_idx + 1, r1.to(tl.bfloat16), mask=mask)
else:
    _norm_rope_partition_kernel_tokens = None


def supports_fused_norm_rope_partition(
    x: torch.Tensor,
    weight: torch.Tensor,
    token_shape: tuple[int, int, int],
    window: tuple[int, int, int],
    *,
    num_heads: int,
    head_dim: int,
) -> bool:
    if _norm_rope_partition_kernel_tokens is None:
        return False
    if torch.is_grad_enabled() and (
        x.requires_grad or weight.requires_grad
    ):
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.device != x.device
        or not weight.is_contiguous()
        or x.ndim != 3
        or head_dim != 128
        or num_heads * head_dim != x.shape[-1]
    ):
        return False
    F, H, W = (int(v) for v in token_shape)
    WF, WH, WW = (int(v) for v in window)
    if F % WF or H % WH or W % WW or WF * WH * WW != 128:
        return False
    return x.shape[1] == F * H * W


def fused_norm_rope_partition(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    token_shape: tuple[int, int, int],
    window: tuple[int, int, int],
    *,
    temporal_offset: int = 0,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor | None:
    if not supports_fused_norm_rope_partition(
        x, weight, token_shape, window,
        num_heads=num_heads, head_dim=head_dim,
    ):
        return None
    if not x.is_contiguous():
        return None
    F, H, W = (int(v) for v in token_shape)
    WF, WH, WW = (int(v) for v in window)
    batch = int(x.shape[0])
    pairs = head_dim // 2
    total_pairs = num_heads * pairs
    block_p = triton.next_power_of_2(total_pairs)
    cos, sin = _rope_rotation(token_shape, head_dim, x.device, int(temporal_offset))
    if cos.shape[0] != F * H * W or cos.shape[1] != pairs:
        return None
    blocks = (F // WF) * (H // WH) * (W // WW)
    out = torch.empty(
        (batch, num_heads, blocks, 128, head_dim),
        device=x.device,
        dtype=x.dtype,
    )
    grid = (batch * F * H * W,)
    _norm_rope_partition_kernel_tokens[grid](
        x,
        weight,
        cos,
        sin,
        out,
        F * H * W,
        x.shape[-1],
        H, W, F,
        WF, WH, WW,
        num_heads, head_dim, pairs, total_pairs,
        float(eps),
        BLOCK_P=block_p,
        D_PAD=triton.next_power_of_2(int(x.shape[-1])),
        num_warps=4,
    )
    return out
