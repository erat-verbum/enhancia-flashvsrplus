#!/usr/bin/env python3
"""
Tiny AutoEncoder for Hunyuan Video (Decoder-only, pruned)
- Inference-only BF16 decoder executor
- Encoder removed
- Transplant/widening helpers removed
- Deepening (IdentityConv2d+ReLU) is now built into the decoder structure itself
"""

from collections import deque

import torch
import torch.nn as nn
from tqdm.auto import tqdm
from collections import namedtuple
from einops import rearrange
import torch.nn.init as init

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - Triton is optional for CPU use.
    triton = None
    tl = None

TWorkItem = namedtuple("TWorkItem", ("input_tensor", "block_index"))

# ----------------------------
# Utility / building blocks
# ----------------------------

class IdentityConv2d(nn.Conv2d):
    """Same-shape Conv2d initialized to identity (Dirac)."""
    def __init__(self, C, kernel_size=3, bias=False):
        pad = kernel_size // 2
        super().__init__(C, C, kernel_size, padding=pad, bias=bias)
        with torch.no_grad():
            init.dirac_(self.weight)
            if self.bias is not None:
                self.bias.zero_()

def conv(n_in, n_out, **kwargs):
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)

class Clamp(nn.Module):
    def forward(self, x):
        value = x.div(3)
        value.tanh_()
        return value.mul_(3)

class MemBlock(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = nn.Sequential(
            conv(n_in * 2, n_out), nn.ReLU(inplace=True),
            conv(n_out, n_out), nn.ReLU(inplace=True),
            conv(n_out, n_out)
        )
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.act = nn.ReLU(inplace=True)
    def forward(self, x, past):
        return self.act(self.conv(torch.cat([x, past], 1)) + self.skip(x))

class TPool(nn.Module):
    def __init__(self, n_f, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f*stride, n_f, 1, bias=False)
    def forward(self, x):
        _NT, C, H, W = x.shape
        return self.conv(x.reshape(-1, self.stride * C, H, W))

class TGrow(nn.Module):
    def __init__(self, n_f, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f, n_f*stride, 1, bias=False)
    def forward(self, x):
        _NT, C, H, W = x.shape
        if x.is_contiguous(memory_format=torch.channels_last):
            # A 1x1 conv on NHWC tensors maps directly to a single GEMM over
            # the channel dimension; cuDNN's 1x1 BF16 path is pathologically
            # slow at large 4K spatial sizes.
            tokens = x.permute(0, 2, 3, 1).reshape(-1, C)
            weight = self.conv.weight.reshape(self.conv.out_channels, C)
            if self.stride == 1 or self.conv.bias is not None:
                out = torch.nn.functional.linear(tokens, weight, self.conv.bias)
                out = out.view(_NT, H, W, self.stride, C)
                return out.permute(0, 3, 4, 1, 2).reshape(_NT * self.stride, C, H, W)
            # Write each temporal output frame straight into NHWC/channels-last
            # storage with per-frame GEMMs.  This avoids materializing both an
            # interleaved [NT,H,W,stride,C] result and a full frame-major copy
            # at 4K (several GiB of transient allocation/copy traffic).  The
            # split GEMMs produce the same BF16 results as the single linear.
            target = torch.empty(
                (_NT * self.stride, H, W, C),
                device=x.device,
                dtype=x.dtype,
            )
            for nt in range(_NT):
                frame_tokens = tokens[nt * H * W : (nt + 1) * H * W]
                for s in range(self.stride):
                    channel_start = s * C
                    weight_s = weight[channel_start : channel_start + C]
                    out_view = target[nt * self.stride + s].view(H * W, C)
                    torch.mm(frame_tokens, weight_s.t(), out=out_view)
            return target.permute(0, 3, 1, 2)
        x = self.conv(x)
        return x.reshape(-1, C, H, W)

class PixelShuffle3d(nn.Module):
    def __init__(self, ff, hh, ww):
        super().__init__()
        self.ff = ff
        self.hh = hh
        self.ww = ww
    def forward(self, x):
        # x: (B, C, F, H, W)
        B, C, F, H, W = x.shape
        if F % self.ff != 0:
            first_frame = x[:, :, 0:1, :, :].repeat(1, 1, self.ff - F % self.ff, 1, 1)
            x = torch.cat([first_frame, x], dim=2)
        return rearrange(
            x,
            'b c (f ff) (h hh) (w ww) -> b (c ff hh ww) f h w',
            ff=self.ff, hh=self.hh, ww=self.ww
        ).transpose(1, 2)

# ----------------------------
# Generic NTCHW graph executor (kept; used by decoder)
# ----------------------------



if triton is not None:
    @triton.jit
    def _fused_uint8_cond_frames_kernel(
        cond_ptr,
        latent_ptr,
        lut_ptr,
        out_ptr,
        F,
        H,
        W,
        OH,
        OW,
        prepend,
        C_COND: tl.constexpr,
        C_LATENT: tl.constexpr,
        C_TOTAL: tl.constexpr,
        C_PAD: tl.constexpr,
        FF: tl.constexpr,
        HH: tl.constexpr,
        WW: tl.constexpr,
    ):
        # One program builds all channels of one output latent frame/pixel
        # in channels-last storage so the decoder can consume it directly.
        pid = tl.program_id(0)
        spatial = OH * OW
        t = pid // spatial
        rem = pid - t * spatial
        oh = rem // OW
        ow = rem - oh * OW
        out_base = out_ptr + pid * C_TOTAL

        offs = tl.arange(0, C_PAD)
        mask = offs < C_COND
        wi = offs % WW
        tmp = offs // WW
        hi = tmp % HH
        tmp = tmp // HH
        fi = tmp % FF
        c = tmp // FF
        padded_frame = t * FF + fi
        src_frame = tl.maximum(padded_frame - prepend, 0)
        in_idx = (
            ((c * F + src_frame) * H + (oh * HH + hi)) * W
            + (ow * WW + wi)
        )
        raw = tl.load(cond_ptr + in_idx, mask=mask, other=0).to(tl.int32)
        val = tl.load(lut_ptr + raw, mask=mask)
        tl.store(out_base + offs, val, mask=mask)

        offs_l = tl.arange(0, 16)
        latent_mask = offs_l < C_LATENT
        lat_idx = ((t * C_LATENT + offs_l) * OH + oh) * OW + ow
        lat = tl.load(latent_ptr + lat_idx, mask=latent_mask, other=0.0)
        tl.store(out_base + C_COND + offs_l, lat, mask=latent_mask)
else:
    _fused_uint8_cond_frames_kernel = None


from inference.preprocessing.triton_uint8 import (
    uint8_norm_lut as _uint8_norm_lut,
    uint8_to_normalized,
)


def _apply_block(block, inputs):
    """Run one decoder block in inference mode."""
    return block(*inputs)


def _apply_parallel_chunk(
    model,
    x,
    mem,
    *,
    show_progress_bar=False,
    channels_last=False,
):
    """Apply one fixed stream chunk in parallel and update memory state."""
    N, T, C, H, W = x.shape
    x = x.reshape(N * T, C, H, W)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    for i, b in enumerate(tqdm(model, disable=not show_progress_bar)):
        if isinstance(b, MemBlock):
            NT, C, H, W = x.shape
            T = NT // N
            _x = x.reshape(N, T, C, H, W)
            first_past = _x[:, 0].mul(0) if mem[i] is None else mem[i]
            past = torch.cat((first_past[:, None], _x[:, :-1]), dim=1).reshape(
                x.shape
            )
            x = _apply_block(b, (x, past))
            # Carry the last input feature at this MemBlock into the next
            # stream chunk. This preserves the temporal dependency of the
            # serial executor across stream calls.
            mem[i] = _x[:, -1]
        else:
            x = _apply_block(b, (x,))
    NT, C_out, H_out, W_out = x.shape
    return x.view(N, NT // N, C_out, H_out, W_out), mem


def apply_model_with_memblocks(
    model,
    x,
    parallel,
    show_progress_bar,
    mem=None,
    channels_last=False,
    prepared_frames=None,
):
    """
    Apply a sequential model with memblocks to the given input.
    Args:
    - model: nn.Sequential of blocks to apply
    - x: input data, of dimensions NTCHW
    - parallel: if True, parallelize over timesteps (fast but uses O(T) memory)
        if False, each timestep will be processed sequentially (slow but uses O(1) memory)
    - channels_last: convert flattened Conv2d inputs to NHWC storage for BF16
        CUDA kernels; this affects layout only.
    - show_progress_bar: if True, enables tqdm progressbar display

    Returns NTCHW tensor of output data.
    """
    assert x.ndim == 5, f"TAEHV operates on NTCHW tensors, but got {x.ndim}-dim tensor"
    N, T, C, H, W = x.shape
    if mem is None:
        mem = [None] * len(model)
    if prepared_frames is not None:
        if parallel or not channels_last or len(prepared_frames) != T:
            raise ValueError("prepared_frames require the serial channels-last path")
        N = 1
    if parallel:
        x, mem = _apply_parallel_chunk(
            model,
            x,
            mem,
            show_progress_bar=show_progress_bar,
            channels_last=channels_last,
        )
    else:
        out = []
        if prepared_frames is not None:
            initial_frames = prepared_frames
        else:
            x4 = x.reshape(N, T * C, H, W)
            initial_frames = x4.chunk(T, dim=1)
            if channels_last:
                # Convert each frame slice once. Converting x4 as a whole first
                # would copy all frames, only for the per-frame channel slices to
                # be copied again because channel slices are not contiguous in NHWC.
                initial_frames = tuple(
                    frame.contiguous(memory_format=torch.channels_last)
                    for frame in initial_frames
                )
        work_queue = deque(TWorkItem(frame, 0) for frame in initial_frames)
        progress_bar = tqdm(range(T), disable=not show_progress_bar)
        while work_queue:
            xt, i = work_queue.popleft()
            if i == 0:
                progress_bar.update(1)
            if i == len(model):
                out.append(xt)
            else:
                b = model[i]
                if isinstance(b, MemBlock):
                    if mem[i] is None:
                        past = xt * 0
                    else:
                        past = mem[i]
                    xt_new = _apply_block(b, (xt, past))
                    # Keep the previous input feature as the next-frame memory.
                    mem[i] = xt
                    work_queue.appendleft(TWorkItem(xt_new, i + 1))
                elif isinstance(b, TPool):
                    if mem[i] is None:
                        mem[i] = []
                    mem[i].append(xt)
                    if len(mem[i]) > b.stride:
                        raise ValueError("TPool internal state invalid.")
                    elif len(mem[i]) == b.stride:
                        N_, C_, H_, W_ = xt.shape
                        xt = _apply_block(
                            b,
                            (torch.cat(mem[i], 1).view(N_*b.stride, C_, H_, W_),),
                        )
                        mem[i] = []
                        work_queue.appendleft(TWorkItem(xt, i + 1))
                elif isinstance(b, TGrow):
                    xt = _apply_block(b, (xt,))
                    NT, C_, H_, W_ = xt.shape
                    if channels_last and NT == N * b.stride:
                        # Frame-major NHWC storage: temporal subframe s for
                        # every batch item is xt[s::stride].
                        chunks = tuple(xt[s::b.stride] for s in reversed(range(b.stride)))
                    else:
                        chunks = reversed(xt.view(N, b.stride*C_, H_, W_).chunk(b.stride, 1))
                    for xt_next in chunks:
                        if channels_last:
                            xt_next = xt_next.contiguous(memory_format=torch.channels_last)
                        work_queue.appendleft(TWorkItem(xt_next, i + 1))
                else:
                    xt = _apply_block(b, (xt,))
                    work_queue.appendleft(TWorkItem(xt, i + 1))
        progress_bar.close()
        x = torch.stack(out, 1)
    return x, mem

# ----------------------------
# Decoder-only TAEHV
# ----------------------------



def _prepare_uint8_cond_frames(x, cond_uint8, pixel_shuffle):
    """Fuse uint8 normalization, PixelShuffle3d, channel concat and NHWC layout.

    Returns one channels-last `[1, C_total, OH, OW]` frame per latent input frame.
    """
    if (
        _fused_uint8_cond_frames_kernel is None
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or cond_uint8.dtype != torch.uint8
    ):
        return None
    if x.ndim != 5 or x.shape[0] != 1 or x.shape[2] != 16:
        return None
    if cond_uint8.ndim != 5 or cond_uint8.shape[:2] != (1, 3):
        return None
    FF, HH, WW = int(pixel_shuffle.ff), int(pixel_shuffle.hh), int(pixel_shuffle.ww)
    if (FF, HH, WW) != (4, 8, 8):
        return None
    F = int(cond_uint8.shape[2])
    H, W = int(cond_uint8.shape[3]), int(cond_uint8.shape[4])
    C_latent = int(x.shape[2])
    T = int(x.shape[1])
    C_total = C_latent + 3 * FF * HH * WW
    OH, OW = int(x.shape[3]), int(x.shape[4])
    if C_latent != 16 or C_total != 784 or T != 4:
        return None
    if H != OH * HH or W != OW * WW:
        return None
    prepend = FF - (F % FF) if F % FF else 0
    if (F + prepend) // FF != T:
        return None
    cond_gpu = cond_uint8.to(device=x.device)
    if not cond_gpu.is_contiguous():
        cond_gpu = cond_gpu.contiguous()
    latent = x[0]
    if not latent.is_contiguous():
        latent = latent.contiguous()
    out_storage = torch.empty(
        (T, OH, OW, C_total), device=x.device, dtype=x.dtype
    )
    lut = _uint8_norm_lut(x.device)
    grid = (T * OH * OW,)
    _fused_uint8_cond_frames_kernel[grid](
        cond_gpu,
        latent,
        lut,
        out_storage,
        F, H, W, OH, OW, prepend,
        C_COND=768,
        C_LATENT=C_total - 768,
        C_TOTAL=C_total,
        C_PAD=1024,
        FF=FF,
        HH=HH,
        WW=WW,
        num_warps=4,
    )
    return tuple(
        out_storage[t].view(1, OH, OW, C_total).permute(0, 3, 1, 2)
        for t in range(T)
    )


class TAEHV(nn.Module):
    image_channels = 3
    supports_uint8_cond = True
    def __init__(
        self,
        checkpoint_path="taehv.pth",
        decoder_time_upscale=(True, True),
        decoder_space_upscale=(True, True, True),
        channels = [256, 128, 64, 64],
        latent_channels = 16
    ):
        """Initialize TAEHV (decoder-only) with built-in deepening after every ReLU.
        Deepening config: how_many_each=1, k=3 (fixed as requested).
        """
        super().__init__()
        self.latent_channels = latent_channels
        n_f = channels
        self.frames_to_trim = 2**sum(decoder_time_upscale) - 1

        # Build the decoder "skeleton"
        base_decoder = nn.Sequential(
            Clamp(), conv(self.latent_channels, n_f[0]), nn.ReLU(inplace=True),

            MemBlock(n_f[0], n_f[0]), MemBlock(n_f[0], n_f[0]), MemBlock(n_f[0], n_f[0]),
            nn.Upsample(scale_factor=2 if decoder_space_upscale[0] else 1),
            TGrow(n_f[0], 1),
            conv(n_f[0], n_f[1], bias=False),

            MemBlock(n_f[1], n_f[1]), MemBlock(n_f[1], n_f[1]), MemBlock(n_f[1], n_f[1]),
            nn.Upsample(scale_factor=2 if decoder_space_upscale[1] else 1),
            TGrow(n_f[1], 2 if decoder_time_upscale[0] else 1),
            conv(n_f[1], n_f[2], bias=False),

            MemBlock(n_f[2], n_f[2]), MemBlock(n_f[2], n_f[2]), MemBlock(n_f[2], n_f[2]),
            nn.Upsample(scale_factor=2 if decoder_space_upscale[2] else 1),
            TGrow(n_f[2], 2 if decoder_time_upscale[1] else 1),
            conv(n_f[2], n_f[3], bias=False),

            nn.ReLU(inplace=True), conv(n_f[3], TAEHV.image_channels),
        )

        # Inline deepening: insert (IdentityConv2d(k=3) + ReLU) after every ReLU
        self.decoder = self._apply_identity_deepen(base_decoder, how_many_each=1, k=3)

        self.pixel_shuffle = PixelShuffle3d(4, 8, 8)

        if checkpoint_path is not None:
            missing_keys = self.load_state_dict(
                self.patch_tgrow_layers(torch.load(checkpoint_path, map_location="cpu", weights_only=True)),
                strict=False
            )
            print('missing_keys', missing_keys)

        # Initialize decoder mem state
        self.mem = [None] * len(self.decoder)
        self.use_channels_last = False

    @staticmethod
    def _apply_identity_deepen(decoder: nn.Sequential, how_many_each=1, k=3) -> nn.Sequential:
        """Return a new Sequential where every nn.ReLU is followed by how_many_each*(IdentityConv2d(k)+ReLU)."""
        new_layers = []
        for b in decoder:
            new_layers.append(b)
            if isinstance(b, nn.ReLU):
                # Deduce channel count from preceding layer
                C = None
                if len(new_layers) >= 2 and isinstance(new_layers[-2], nn.Conv2d):
                    C = new_layers[-2].out_channels
                elif len(new_layers) >= 2 and isinstance(new_layers[-2], MemBlock):
                    C = new_layers[-2].conv[-1].out_channels
                if C is not None:
                    for _ in range(how_many_each):
                        new_layers.append(IdentityConv2d(C, kernel_size=k, bias=False))
                        new_layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*new_layers)

    def patch_tgrow_layers(self, sd):
        """Patch TGrow layers to use a smaller kernel if needed (decoder-only)."""
        new_sd = self.state_dict()
        for i, layer in enumerate(self.decoder):
            if isinstance(layer, TGrow):
                key = f"decoder.{i}.conv.weight"
                if key in sd and sd[key].shape[0] > new_sd[key].shape[0]:
                    sd[key] = sd[key][-new_sd[key].shape[0]:]
        return sd

    def decode_video(
        self, x, parallel=True, show_progress_bar=False, cond=None,
        cond_uint8=None,
    ):
        """Decode a sequence of frames from latents.

        x: NTCHW latent tensor; returns NTCHW RGB in ~[0, 1].
        """
        trim_flag = self.mem[-8] is None  # keeps original relative check

        prepared_frames = None
        if cond_uint8 is not None:
            if cond is not None:
                raise ValueError("Provide cond or cond_uint8, not both")
            if not parallel and self.use_channels_last:
                pixel = self.pixel_shuffle
                # Only the fixed decoder pixel shuffle geometry has a fused
                # uint8 conditioning path; otherwise normalize and use cond.
                if (
                    pixel.ff == 4 and pixel.hh == 8 and pixel.ww == 8
                    and x.ndim == 5 and x.shape[1] == 4 and x.shape[2] == 16
                ):
                    prepared_frames = _prepare_uint8_cond_frames(
                        x, cond_uint8, pixel
                    )
                    if prepared_frames is not None:
                        T = len(prepared_frames)
                        x, self.mem = apply_model_with_memblocks(
                            self.decoder,
                            x,
                            parallel,
                            show_progress_bar,
                            mem=self.mem,
                            channels_last=True,
                            prepared_frames=prepared_frames,
                        )
                        if trim_flag:
                            return x[:, self.frames_to_trim:]
                        return x
            # Fallback: normalize uint8 with the exact LUT/arithmetic and use
            # the standard pixel-shuffle/cat path (CPU, FP16/FP32, parallel,
            # non-default geometry, or partial latent chunks).
            cond = uint8_to_normalized(
                cond_uint8, device=x.device, dtype=x.dtype
            )
        if cond is not None:
            x = torch.cat([self.pixel_shuffle(cond), x], dim=2)

        x, self.mem = apply_model_with_memblocks(
            self.decoder,
            x,
            parallel,
            show_progress_bar,
            mem=self.mem,
            channels_last=self.use_channels_last,
        )

        if trim_flag:
            return x[:, self.frames_to_trim:]
        return x

    def forward(self, *args, **kwargs):
        raise NotImplementedError("Decoder-only model: call decode_video(...) instead.")

    def clean_mem(self):
        self.mem = [None] * len(self.decoder)

class DotDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__

class TAEW2_1DiffusersWrapper(nn.Module):
    def __init__(self, pretrained_path=None, channels = [256, 128, 64, 64]):
        super().__init__()
        self.dtype = torch.bfloat16
        self.device = "cuda"
        self.taehv = TAEHV(pretrained_path, channels = channels).to(self.dtype)
        self.temperal_downsample = [True, True, False]  # [sic]
        self.config = DotDict(scaling_factor=1.0, latents_mean=torch.zeros(16), z_dim=16, latents_std=torch.ones(16))

    def decode(self, latents, return_dict=None):
        n, c, t, h, w = latents.shape
        return (
            self.taehv.decode_video(
                latents.transpose(1, 2), parallel=False
            ).transpose(1, 2).mul(2).sub(1),
        )

    def stream_decode_with_cond(self, latents, tiled=False, cond=None):
        n, c, t, h, w = latents.shape
        return self.taehv.decode_video(
            latents.transpose(1, 2), parallel=False, cond=cond
        ).transpose(1, 2).mul(2).sub(1)

    def clean_mem(self):
        self.taehv.clean_mem()

# ----------------------------
# Simplified builder (no small, no transplant, no post-hoc deepening)
# ----------------------------

def build_tcdecoder(new_channels = [512, 256, 128, 128],
                                  device="cuda",
                                  dtype=torch.bfloat16,
                                  new_latent_channels=None):
    """
    构建“更宽”的 decoder；深度增强（IdentityConv2d+ReLU）已在 TAEHV 内部完成。
    - 不创建 small / 不做移植
    - base_ckpt_path 参数保留但不使用（接口兼容）

    返回：big （单个模型）
    """
    if new_latent_channels is not None:
        big = TAEHV(checkpoint_path=None, channels=new_channels, latent_channels=new_latent_channels).to(device).to(dtype).eval()
    else:
        big = TAEHV(checkpoint_path=None, channels=new_channels).to(device).to(dtype).eval()

    big.clean_mem()
    return big
