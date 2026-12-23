"""Exact uint8 -> normalized BF16 conversion on CUDA via a 256-entry LUT."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional CUDA path
    triton = None
    tl = None


_UINT8_NORM_LUT: dict[tuple, torch.Tensor] = {}


def _device_key(device: torch.device) -> tuple[str, int | None]:
    target = torch.device(device)
    index = target.index
    if target.type == "cuda" and index is None:
        index = torch.cuda.current_device()
    return (target.type, index)


def uint8_norm_lut(device: torch.device) -> torch.Tensor:
    """BF16 values matching ``u8.float().div_(127.5).sub_(1.0).to(bf16)``."""
    key = _device_key(device)
    lut = _UINT8_NORM_LUT.get(key)
    if lut is None:
        values = torch.arange(256, device=device, dtype=torch.float32)
        divisor = torch.tensor(127.5, device=device, dtype=torch.float32)
        lut = values.div_(divisor).sub_(1.0).to(torch.bfloat16).contiguous()
        _UINT8_NORM_LUT[key] = lut
    return lut


if triton is not None:
    @triton.jit
    def _uint8_to_bf16_lut_kernel(
        src_ptr, out_ptr, lut_ptr, n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        raw = tl.load(src_ptr + offs, mask=mask, other=0).to(tl.int32)
        value = tl.load(lut_ptr + raw, mask=mask)
        tl.store(out_ptr + offs, value, mask=mask)
else:
    _uint8_to_bf16_lut_kernel = None


def uint8_to_normalized(
    value: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Upload/normalize uint8 frames to [-1,1] with exact LUT rounding."""
    if (
        _uint8_to_bf16_lut_kernel is not None
        and value.dtype == torch.uint8
        and dtype == torch.bfloat16
        and torch.device(device).type == "cuda"
    ):
        src = value.to(device=device, non_blocking=False)
        if not src.is_contiguous():
            src = src.contiguous()
        out = torch.empty(src.shape, device=device, dtype=torch.bfloat16)
        n = src.numel()
        if n:
            block = 1024
            grid = (triton.cdiv(n, block),)
            _uint8_to_bf16_lut_kernel[grid](
                src, out, uint8_norm_lut(torch.device(device)), n,
                BLOCK=block, num_warps=4,
            )
        return out
    # CPU/general fallback, preserving the original arithmetic order without
    # mutating the caller's tensor when it is already floating point.
    x = value.to(device=device, non_blocking=False).float()
    divisor = torch.tensor(127.5, device=device, dtype=torch.float32)
    x = x.div(divisor).sub(1.0)
    return x.to(dtype=dtype)
