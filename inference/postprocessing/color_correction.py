from __future__ import annotations

import torch
import torch.nn.functional as F


_GAUSSIAN_3X3 = (
    (0.0625, 0.125, 0.0625),
    (0.125, 0.25, 0.125),
    (0.0625, 0.125, 0.0625),
)


_KERNEL_CACHE: dict[tuple, torch.Tensor] = {}


def _gaussian_weight(value: torch.Tensor, channels: int) -> torch.Tensor:
    key = (channels, value.device.type, value.device.index, value.dtype)
    weight = _KERNEL_CACHE.get(key)
    if weight is None:
        base = value.new_tensor(_GAUSSIAN_3X3).view(1, 1, 3, 3)
        weight = base.expand(channels, 1, 3, 3).contiguous()
        _KERNEL_CACHE[key] = weight
    return weight


def _wavelet_blur(value: torch.Tensor, radius: int) -> torch.Tensor:
    channels = value.shape[1]
    weight = _gaussian_weight(value, channels)
    padded = F.pad(value, (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(
        padded,
        weight,
        stride=1,
        padding=0,
        dilation=radius,
        groups=channels,
    )


def _wavelet_low_frequency(value: torch.Tensor, levels: int) -> torch.Tensor:
    low = value
    for level in range(levels):
        low = _wavelet_blur(low, 2**level)
    return low


class WaveletColorCorrector:
    """Match generated low-frequency color to LQ while retaining output detail."""

    def __init__(self, *, levels: int = 5, chunk_size: int = 16):
        if levels <= 0:
            raise ValueError("levels must be positive")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.levels = levels
        self.chunk_size = chunk_size

    accepts_uint8_reference = True

    @torch.no_grad()
    def __call__(self, generated: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if generated.ndim != 5 or reference.ndim != 5:
            raise ValueError("generated and reference must be [B,C,F,H,W]")
        if generated.shape != reference.shape:
            raise ValueError(
                "generated and reference must have identical shapes, got "
                f"{tuple(generated.shape)} and {tuple(reference.shape)}"
            )
        if generated.shape[1] != 3:
            raise ValueError("wavelet color correction requires three RGB channels")

        output_dtype = generated.dtype
        frame_count = generated.shape[2]
        if frame_count == 0:
            return torch.empty_like(generated)

        # Production calls this with one <=chunk_size slice at a time.  Avoid
        # allocating/copying a second full segment buffer in that case.
        single_chunk = frame_count <= self.chunk_size
        corrected_video = None if single_chunk else torch.empty_like(generated)
        result_chunk = None
        for start in range(0, frame_count, self.chunk_size):
            stop = min(start + self.chunk_size, frame_count)
            gen_chunk = generated[:, :, start:stop]
            if gen_chunk.transpose(1, 2).is_contiguous():
                content = gen_chunk.transpose(1, 2).reshape(
                    -1, 3, *generated.shape[-2:]
                ).float()
            else:
                content = gen_chunk.permute(0, 2, 1, 3, 4)
                content = content.reshape(-1, 3, *generated.shape[-2:]).float()
            ref_chunk = reference[:, :, start:stop]
            if ref_chunk.dtype == torch.uint8:
                style = ref_chunk.to(device=generated.device)
                style = style.permute(0, 2, 1, 3, 4).reshape(
                    -1, 3, *generated.shape[-2:]
                ).float()
                style.div_(torch.tensor(127.5, device=style.device, dtype=torch.float32))
                style.sub_(1.0)
            else:
                style = ref_chunk.to(device=generated.device, dtype=torch.float32)
                style = style.permute(0, 2, 1, 3, 4).reshape(
                    -1, 3, *generated.shape[-2:]
                )

            content_low = _wavelet_low_frequency(content, self.levels)
            style_low = _wavelet_low_frequency(style, self.levels)
            corrected = content - content_low
            corrected.add_(style_low)
            corrected.clamp_(-1.0, 1.0)
            corrected = corrected.reshape(
                generated.shape[0], stop - start, 3, *generated.shape[-2:]
            ).permute(0, 2, 1, 3, 4)
            corrected = corrected.to(dtype=output_dtype)
            if single_chunk:
                result_chunk = corrected
            else:
                corrected_video[:, :, start:stop] = corrected

        return result_chunk if single_chunk else corrected_video
