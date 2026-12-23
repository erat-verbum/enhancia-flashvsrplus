from __future__ import annotations

import math
from collections import OrderedDict

import torch

try:  # Optional inference-only CUDA path.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - Triton is optional for CPU use.
    triton = None
    tl = None


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    if dim % 2:
        raise ValueError("Sinusoidal embedding dimension must be even")
    # FlashVSR 1.1/Wan computes this in float64 and casts back to the
    # timestep dtype. Keeping that detail matters for BF16 checkpoint parity.
    frequencies = torch.outer(
        position.to(torch.float64).flatten(),
        torch.pow(
            10000.0,
            -torch.arange(dim // 2, device=position.device, dtype=torch.float64)
            / (dim // 2),
        ),
    )
    return torch.cat([frequencies.cos(), frequencies.sin()], dim=-1).to(position.dtype)


def _axis_pair_counts(num_pairs: int) -> tuple[int, int, int]:
    base = num_pairs // 3
    return num_pairs - 2 * base, base, base


def rope_angles_3d(
    shape: tuple[int, int, int],
    head_dim: int,
    device: torch.device,
    theta: float = 10000.0,
    temporal_offset: int = 0,
) -> torch.Tensor:
    if head_dim % 2:
        raise ValueError("RoPE head dimension must be even")
    frames, height, width = shape
    pair_counts = _axis_pair_counts(head_dim // 2)
    axes = (
        torch.arange(
            temporal_offset, temporal_offset + frames, device=device
        ).view(frames, 1, 1).expand(frames, height, width),
        torch.arange(height, device=device).view(1, height, 1).expand(frames, height, width),
        torch.arange(width, device=device).view(1, 1, width).expand(frames, height, width),
    )
    chunks = []
    for positions, pairs in zip(axes, pair_counts):
        inverse = theta ** (-torch.arange(pairs, device=device).float() / max(pairs, 1))
        chunks.append(positions.reshape(-1, 1).float() * inverse)
    return torch.cat(chunks, dim=-1)


_ROPE_ROTATION_CACHE: "OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
_ROPE_ROTATION_CACHE_SIZE = 2


def clear_rope_rotation_cache() -> None:
    _ROPE_ROTATION_CACHE.clear()


def _rope_rotation(
    shape: tuple[int, int, int],
    head_dim: int,
    device: torch.device,
    temporal_offset: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (
        tuple(int(v) for v in shape),
        int(head_dim),
        device.type,
        device.index,
        int(temporal_offset),
    )
    cached = _ROPE_ROTATION_CACHE.get(key)
    if cached is not None:
        _ROPE_ROTATION_CACHE.move_to_end(key)
        return cached
    angles = rope_angles_3d(
        shape, head_dim, device, temporal_offset=temporal_offset
    )
    cos = angles.cos().contiguous()
    sin = angles.sin().contiguous()
    _ROPE_ROTATION_CACHE[key] = (cos, sin)
    while len(_ROPE_ROTATION_CACHE) > _ROPE_ROTATION_CACHE_SIZE:
        _ROPE_ROTATION_CACHE.popitem(last=False)
    return cos, sin


if triton is not None:
    @triton.jit
    def _rope_3d_kernel(
        x_ptr,
        out_ptr,
        cos_ptr,
        sin_ptr,
        H,
        S,
        pairs: tl.constexpr,
        head_dim: tl.constexpr,
        stride_xb,
        stride_xh,
        stride_xs,
        stride_ob,
        stride_oh,
        stride_os,
        stride_cs,
        stride_cp,
        BLOCK_S: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        bh = tl.program_id(1)
        p0 = tl.program_id(2) * BLOCK_P
        b = bh // H
        h = bh % H
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_p = p0 + tl.arange(0, BLOCK_P)
        mask_s = offs_s < S
        mask_p = offs_p < pairs
        mask = mask_s[:, None] & mask_p[None, :]
        c = tl.load(
            cos_ptr + offs_s[:, None] * stride_cs + offs_p[None, :] * stride_cp,
            mask=mask,
            other=1.0,
        )
        sn = tl.load(
            sin_ptr + offs_s[:, None] * stride_cs + offs_p[None, :] * stride_cp,
            mask=mask,
            other=0.0,
        )
        base_x = (
            x_ptr
            + b * stride_xb
            + h * stride_xh
            + offs_s[:, None] * stride_xs
            + 2 * offs_p[None, :]
        )
        base_o = (
            out_ptr
            + b * stride_ob
            + h * stride_oh
            + offs_s[:, None] * stride_os
            + 2 * offs_p[None, :]
        )
        first = tl.load(base_x, mask=mask, other=0.0).to(tl.float32)
        second = tl.load(base_x + 1, mask=mask, other=0.0).to(tl.float32)
        r0 = first * c - second * sn
        r1 = second * c + first * sn
        tl.store(base_o, r0.to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(base_o + 1, r1.to(out_ptr.dtype.element_ty), mask=mask)
else:
    _rope_3d_kernel = None


def apply_rope_3d(
    x: torch.Tensor,
    shape: tuple[int, int, int],
    *,
    temporal_offset: int = 0,
) -> torch.Tensor:
    if (
        _rope_3d_kernel is not None
        and x.is_cuda
        and x.ndim == 4
        and x.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and x.shape[-1] % 2 == 0
        and not (x.requires_grad and torch.is_grad_enabled())
        and x.shape[2] == int(shape[0]) * int(shape[1]) * int(shape[2])
    ):
        batch, heads, tokens, head_dim = x.shape
        pairs = head_dim // 2
        cos, sin = _rope_rotation(
            shape, head_dim, x.device, int(temporal_offset)
        )
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        block_s = 4
        block_p = 64
        grid = (
            triton.cdiv(tokens, block_s),
            batch * heads,
            triton.cdiv(pairs, block_p),
        )
        _rope_3d_kernel[grid](
            x,
            out,
            cos,
            sin,
            heads,
            tokens,
            pairs,
            head_dim,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            cos.stride(0),
            cos.stride(1),
            BLOCK_S=block_s,
            BLOCK_P=block_p,
            num_warps=4,
        )
        return out
    angles = rope_angles_3d(
        shape, x.shape[-1], x.device, temporal_offset=temporal_offset
    ).to(dtype=torch.float64)
    x_float = x.to(torch.float64).reshape(*x.shape[:-1], -1, 2)
    cos = angles.cos().view(1, 1, angles.shape[0], -1)
    sin = angles.sin().view(1, 1, angles.shape[0], -1)
    first, second = x_float[..., 0], x_float[..., 1]
    rotated = torch.stack((first * cos - second * sin, second * cos + first * sin), dim=-1)
    return rotated.flatten(-2).to(dtype=x.dtype)
