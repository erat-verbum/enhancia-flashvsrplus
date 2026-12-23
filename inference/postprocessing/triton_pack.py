"""Fused BF16 frame-major -> RGB48LE uint16 NHWC packing for AV1 writer."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except Exception:  # pragma: no cover - optional CUDA path
    triton = None
    tl = None
    libdevice = None


if triton is not None:
    @triton.jit
    def _pack_rgb48_kernel(
        src_ptr,
        out_ptr,
        H,
        W,
        total_pixels,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pix = pid * BLOCK + tl.arange(0, BLOCK)
        mask = pix < total_pixels
        hw = H * W
        f = pix // hw
        rem = pix - f * hw
        h = rem // W
        w = rem - h * W
        c = tl.arange(0, 4)
        cmask = c < 3
        mask2 = mask[:, None] & cmask[None, :]
        src_idx = (
            ((f[:, None] * 3 + c[None, :]) * H + h[:, None]) * W
            + w[:, None]
        )
        # PyTorch reference:
        # clamp -> add_(1) -> mul_(32767.5) -> round_ (ties-to-even) ->
        # clamp_(0,65535) -> uint16.
        x = tl.load(src_ptr + src_idx, mask=mask2, other=0.0).to(tl.float32)
        x = tl.minimum(tl.maximum(x, -1.0), 1.0)
        x = x + 1.0
        x = x * 32767.5
        x = libdevice.rint(x)
        x = tl.minimum(tl.maximum(x, 0.0), 65535.0)
        out = x.to(tl.uint16)
        out_idx = pix[:, None] * 3 + c[None, :]
        tl.store(out_ptr + out_idx, out, mask=mask2)
else:
    _pack_rgb48_kernel = None


def pack_bf16_frames_to_rgb48(frames: torch.Tensor) -> torch.Tensor | None:
    """Pack contiguous CUDA BF16 [F,3,H,W] frames into uint16 [F,H,W,3]."""
    if (
        _pack_rgb48_kernel is None
        or not frames.is_cuda
        or frames.dtype != torch.bfloat16
        or frames.ndim != 4
        or frames.shape[1] != 3
        or not frames.is_contiguous()
    ):
        return None
    F, C, H, W = frames.shape
    out = torch.empty((F, H, W, C), dtype=torch.uint16, device=frames.device)
    if F == 0:
        return out
    total = F * H * W
    block = 128
    grid = (triton.cdiv(total, block),)
    _pack_rgb48_kernel[grid](
        frames, out, H, W, total,
        BLOCK=block, num_warps=4,
    )
    return out
