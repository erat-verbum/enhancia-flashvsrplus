from __future__ import annotations

from typing import Callable
import inspect

import torch

from inference.config import TEMPORAL_DOWNSAMPLE
from inference.preprocessing import TemporalVideoStream, repeat_last_frame, truncate_video_frames
from inference.preprocessing.triton_uint8 import uint8_to_normalized
from inference.streaming import StreamState
from inference.streaming.memory_policy import choose_stream_cache_offload
from inference.postprocessing import WaveletColorCorrector

from .base import BaseRunner, RunnerOutput


def _lq_to_model(value, *, device, dtype, encoded_uint8: bool):
    if not encoded_uint8:
        return value.to(device=device, dtype=dtype)
    return uint8_to_normalized(value, device=device, dtype=dtype)


_REF_DIVISORS: dict[tuple, torch.Tensor] = {}


def _reference_divisor(device) -> torch.Tensor:
    key = (device.type, device.index)
    divisor = _REF_DIVISORS.get(key)
    if divisor is None:
        divisor = torch.tensor(127.5, device=device, dtype=torch.float32)
        _REF_DIVISORS[key] = divisor
    return divisor


def _reference_to_device(value, *, device, encoded_uint8: bool):
    if not encoded_uint8:
        return value.to(device=device, dtype=torch.float32, non_blocking=False)
    x = value.to(device=device, non_blocking=False).float()
    x.div_(_reference_divisor(device)).sub_(1.0)
    return x


def _release_host_cache() -> None:
    """Return unused pinned-host blocks to the CUDA driver when supported."""
    fn = getattr(torch._C, "_host_emptyCache", None)
    if fn is not None:
        try:
            fn()
        except Exception:
            pass


def _accepts_kwarg(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True
    return name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _move_tree(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device=device, non_blocking=False)
    if isinstance(value, list):
        return [_move_tree(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_tree(item, device) for item in value)
    if isinstance(value, dict):
        return {key: _move_tree(item, device) for key, item in value.items()}
    return value


def _offload_dit(
    bundle, state, device, *, move_weights: bool = True, drop_cache: bool = False
):
    if drop_cache:
        # No further DiT chunk will consume these caches; free them directly
        # instead of paying a full host copy.
        if state.attention_cache_transfer_stream is not None:
            state.attention_cache_transfer_stream.synchronize()
        prefetch_stream = getattr(state, "attention_cache_prefetch_stream", None)
        if prefetch_stream is not None:
            prefetch_stream.synchronize()
        state.attention_cache_ready_events.clear()
        state.attention_cache.clear()
        projection = bundle.denoiser.LQ_proj_in
        for name in ("_stream_cache1", "_stream_cache2"):
            setattr(projection, name, None)
        if move_weights:
            bundle.denoiser.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _release_host_cache()
        return
    # When no KV layers are offloaded the DiT fits alongside the decoder on
    # the same device; moving the full model to CPU every segment is pure
    # overhead (notably at 2K).
    if not state.attention_cache_offload_layers:
        return
    if state.attention_cache_transfer_stream is not None:
        state.attention_cache_transfer_stream.synchronize()
    prefetch_stream = getattr(state, "attention_cache_prefetch_stream", None)
    if prefetch_stream is not None:
        prefetch_stream.synchronize()
    state.attention_cache_ready_events.clear()
    state.attention_cache = _move_tree(state.attention_cache, "cpu")
    _release_host_cache()
    if not move_weights:
        return
    projection = bundle.denoiser.LQ_proj_in
    for name in ("_stream_cache1", "_stream_cache2"):
        setattr(projection, name, _move_tree(getattr(projection, name, None), "cpu"))
    bundle.denoiser.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _restore_dit(bundle, state, device, *, move_weights: bool = True):
    if not state.attention_cache_offload_layers:
        return
    if move_weights:
        bundle.denoiser.to(device)
    # Attention copies each CPU cache on demand. Restoring all layers eagerly
    # would defeat the base auto-offload policy and cause a transient VRAM peak.


def _apply_segment_color(segment_color, segment_video, reference, device):
    ref = reference[:, :, :segment_video.shape[2]]
    chunk = max(int(getattr(segment_color, "chunk_size", 8)), 1)
    use_cuda = device.type == "cuda" and torch.cuda.is_available()
    accepts_raw_uint8 = bool(
        getattr(segment_color, "accepts_uint8_reference", False)
    )
    for start in range(0, segment_video.shape[2], chunk):
        stop = min(start + chunk, segment_video.shape[2])
        gen_chunk = segment_video[:, :, start:stop]
        ref_chunk = ref[:, :, start:stop]
        ref_arg = ref_chunk
        if ref_chunk.dtype == torch.uint8 and not accepts_raw_uint8:
            ref_arg = _reference_to_device(
                ref_chunk, device=device, encoded_uint8=True
            )
        corrected = None
        if use_cuda:
            try:
                gen_gpu = gen_chunk.to(device=device, non_blocking=False)
                ref_gpu = ref_arg.to(device=device, non_blocking=False)
                corrected = segment_color(gen_gpu, ref_gpu).to("cpu")
                del gen_gpu, ref_gpu
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                use_cuda = False
        if corrected is None:
            ref_cpu = ref_arg
            if ref_cpu.device.type != "cpu":
                ref_cpu = ref_cpu.to(device="cpu")
            corrected = segment_color(gen_chunk, ref_cpu)
        gen_chunk.copy_(corrected)
        del corrected
    return segment_video


def _deliver_segment(
    segment_video,
    reference,
    segment_color,
    segment_writer,
    outputs,
    device,
    gpu_stream: bool,
    encoded_uint8: bool = False,
):
    """Color-correct and emit a segment, streaming GPU chunks when supported."""
    chunk = (
        max(int(getattr(segment_color, "chunk_size", 8)), 1)
        if segment_color is not None else 8
    )
    if segment_color is not None and segment_video.shape[2]:
        if gpu_stream:
            ref = reference[:, :, : segment_video.shape[2]]
            for start in range(0, segment_video.shape[2], chunk):
                stop = min(start + chunk, segment_video.shape[2])
                gen_chunk = segment_video[:, :, start:stop]
                if encoded_uint8 and getattr(segment_color, "accepts_uint8_reference", False):
                    # Let color correction normalize the compact uint8 reference
                    # directly into its frame-major FP32 workspace, avoiding a
                    # full-size NCHW FP32 upload/normalize copy.
                    ref_gpu = ref[:, :, start:stop]
                else:
                    ref_gpu = _reference_to_device(
                        ref[:, :, start:stop], device=device,
                        encoded_uint8=encoded_uint8,
                    )
                corrected = segment_color(gen_chunk, ref_gpu)
                segment_writer.append_gpu(corrected)
                del gen_chunk, ref_gpu, corrected
            del ref
            return segment_video
        segment_video = _apply_segment_color(
            segment_color, segment_video, reference, device
        )
    if segment_writer is not None:
        if gpu_stream:
            for start in range(0, segment_video.shape[2], chunk):
                stop = min(start + chunk, segment_video.shape[2])
                segment_writer.append_gpu(segment_video[:, :, start:stop])
        else:
            segment_writer.append(segment_video)
    else:
        outputs.append(segment_video)
    return segment_video


def _merge_segment_groups(value, factor, *, first, mode, sigma):
    if factor == 1:
        return value
    if first:
        head, tail = value[:, :, :1], value[:, :, 1:]
    else:
        head, tail = None, value
    if tail.shape[2] % factor:
        raise RuntimeError("decode segment is not aligned to temporal merge groups")
    tail = tail.reshape(value.shape[0], value.shape[1], -1, factor, *value.shape[-2:])
    if mode == "first":
        merged = tail[:, :, :, 0]
    else:
        positions = torch.arange(factor, device=value.device, dtype=torch.float32)
        weights = torch.exp(-0.5 * ((positions - (factor - 1) / 2) / sigma).square())
        weights = weights / weights.sum()
        merged = (tail.float() * weights.view(1, 1, 1, factor, 1, 1)).sum(dim=3).to(value.dtype)
    return merged if head is None else torch.cat((head, merged), dim=2)


class _LazyReferenceWindow:
    """Sliceable lazy view over a TemporalVideoStream window.

    Avoids materializing an entire decode-segment reference tensor (multi-GiB
    at larger decode intervals); each decoder microstep only requests its own
    bounded frame slice.
    """

    def __init__(self, stream, start: int, stop: int) -> None:
        self.stream = stream
        self.start = int(start)
        self.stop = int(stop)
        stream.ensure(self.stop)
        frame = stream.last_frame
        if frame is None:
            # Materialize once to validate and obtain spatial dimensions.
            value = stream.window(self.start, self.stop)
            frame = value[:, :, :1]
            self._fallback = value
        else:
            self._fallback = None
        self.shape = (int(frame.shape[0]), int(frame.shape[1]), self.stop - self.start, int(frame.shape[-2]), int(frame.shape[-1]))
        self._empty = None

    def __getitem__(self, key):
        if self._fallback is not None:
            return self._fallback[key]
        if (
            isinstance(key, tuple)
            and len(key) in (3, 5)
            and key[0] == slice(None)
            and key[1] == slice(None)
            and isinstance(key[2], slice)
            and (len(key) == 3 or (key[3] == slice(None) and key[4] == slice(None)))
        ):
            fs = key[2]
            if fs.step not in (None, 1):
                raise ValueError("lazy reference window only supports unit frame steps")
            lo = 0 if fs.start is None else fs.start
            hi = self.stop - self.start if fs.stop is None else fs.stop
            if lo < 0:
                lo = max(0, (self.stop - self.start) + lo)
            if hi < 0:
                hi = max(0, (self.stop - self.start) + hi)
            if hi <= lo:
                if self._empty is None:
                    frame = self.stream.last_frame
                    self._empty = torch.empty(
                        (self.shape[0], self.shape[1], 0, self.shape[3], self.shape[4]),
                        dtype=frame.dtype, device=frame.device,
                    )
                return self._empty
            if lo < 0 or hi > self.stop - self.start:
                lo = max(0, lo)
                hi = min(self.stop - self.start, hi)
                if hi <= lo:
                    if self._empty is None:
                        frame = self.stream.last_frame
                        self._empty = torch.empty(
                            (self.shape[0], self.shape[1], 0, self.shape[3], self.shape[4]),
                            dtype=frame.dtype, device=frame.device,
                        )
                    return self._empty
            return self.stream.window(self.start + lo, self.start + hi)
        raise TypeError(f"Unsupported lazy reference indexing: {key!r}")


class _StreamSegmentDeliverer:
    """Incrementally color-correct/write TinyDecoder microstep outputs."""

    def __init__(
        self,
        *,
        segment_color,
        segment_writer,
        outputs,
        device,
        chunk_size: int,
        frame_limit: int | None,
        encoded_uint8: bool,
    ) -> None:
        self.segment_color = segment_color
        self.segment_writer = segment_writer
        self.outputs = outputs
        self.device = device
        self.chunk_size = max(int(chunk_size), 1)
        self.frame_limit = frame_limit
        self.encoded_uint8 = encoded_uint8
        self.delivered_frames = 0
        self._entries = []  # [generated [1,3,F,H,W], reference [1,3,F,H,W], offset]
        self._pending = 0

    def microstep(self, current: torch.Tensor, reference: torch.Tensor) -> None:
        if self.frame_limit is not None:
            if self.delivered_frames + self._pending >= self.frame_limit:
                return
            take = self.frame_limit - self.delivered_frames - self._pending
            if take < current.shape[2]:
                current = current[:, :, :take]
                reference = reference[:, :, :take]
        if current.shape[2] == 0:
            return
        self._entries.append([current, reference, 0])
        self._pending += int(current.shape[2])
        self._drain(final=False)

    def flush(self) -> None:
        self._drain(final=True)

    def _take_chunk(self, count: int):
        gen_parts = []
        ref_parts = []
        remaining = count
        while remaining > 0:
            gen, ref, offset = self._entries[0]
            available = int(gen.shape[2]) - offset
            take = min(remaining, available)
            gen_parts.append(gen[:, :, offset : offset + take])
            ref_parts.append(ref[:, :, offset : offset + take])
            remaining -= take
            self._pending -= take
            if take == available:
                self._entries.pop(0)
            else:
                self._entries[0][2] = offset + take
        if len(gen_parts) == 1:
            gen = gen_parts[0]
        else:
            gen = torch.cat(
                [part.transpose(1, 2) for part in gen_parts], dim=1
            ).transpose(1, 2)
        if len(ref_parts) == 1:
            ref = ref_parts[0]
        else:
            ref = torch.cat(ref_parts, dim=2)
        return gen, ref

    def _drain(self, *, final: bool) -> None:
        while self._pending >= self.chunk_size or (final and self._pending > 0):
            count = min(self.chunk_size, self._pending)
            gen, ref = self._take_chunk(count)
            if self.segment_color is not None:
                if self.encoded_uint8 and getattr(
                    self.segment_color, "accepts_uint8_reference", False
                ):
                    ref_arg = ref
                else:
                    ref_arg = _reference_to_device(
                        ref, device=self.device, encoded_uint8=self.encoded_uint8
                    )
                try:
                    corrected = self.segment_color(gen, ref_arg)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    gen_cpu = gen.detach().to("cpu")
                    if self.encoded_uint8 and getattr(
                        self.segment_color, "accepts_uint8_reference", False
                    ):
                        ref_cpu = ref.detach().to("cpu")
                    elif ref.dtype == torch.uint8:
                        ref_cpu = _reference_to_device(
                            ref, device=torch.device("cpu"), encoded_uint8=True
                        )
                    else:
                        ref_cpu = ref.detach().to("cpu")
                    corrected = self.segment_color(gen_cpu, ref_cpu)
                    del gen_cpu, ref_cpu
                del ref_arg
                if self.segment_writer is not None:
                    self.segment_writer.append_gpu(corrected)
                else:
                    self.outputs.append(corrected)
                del corrected
            else:
                if self.segment_writer is not None:
                    self.segment_writer.append_gpu(gen)
                else:
                    self.outputs.append(gen)
            self.delivered_frames += count
            del gen, ref


class StreamRunner(BaseRunner):
    def _stream_noise_chunk(
        self,
        lq_video: torch.Tensor,
        latent_frames: int,
        *,
        generator: torch.Generator,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        batch, _, _, height, width = lq_video.shape
        return torch.randn(
            batch,
            self.config.latent_channels,
            latent_frames,
            height // self.config.spatial_downsample,
            width // self.config.spatial_downsample,
            generator=generator,
            device=device,
            dtype=dtype,
        )

    @staticmethod
    def _append_conditions(
        accumulated: list[torch.Tensor] | None,
        current: list[torch.Tensor] | None,
    ) -> list[torch.Tensor] | None:
        if current is None:
            return accumulated
        if accumulated is None:
            return list(current)
        if len(accumulated) != len(current):
            raise ValueError("LQ projection returned inconsistent layer counts")
        return [torch.cat([old, new], dim=1) for old, new in zip(accumulated, current)]

    def _project_lq_chunk(
        self,
        lq_video: torch.Tensor,
        process_index: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        frame_offset: int = 0,
        encoded_uint8: bool = False,
    ) -> list[torch.Tensor]:
        projection = getattr(self.bundle.denoiser, "LQ_proj_in", None)
        if projection is None or not hasattr(projection, "stream_forward"):
            raise TypeError("FlashVSR stream inference requires LQProjection.stream_forward")
        parts: list[list[torch.Tensor]] = []
        if process_index == 0:
            first = _lq_to_model(
                lq_video[:, :, :1], device=device, dtype=dtype,
                encoded_uint8=encoded_uint8,
            )
            produced = projection.stream_forward(first)
            del first
            if produced is not None:
                parts.append(produced)
        chunk_latents = self.config.streaming.chunk_latents
        for inner in range(chunk_latents):
            latent_index = process_index * chunk_latents + inner
            start = 1 + latent_index * TEMPORAL_DOWNSAMPLE - frame_offset
            end = start + TEMPORAL_DOWNSAMPLE
            clip = _lq_to_model(
                lq_video[:, :, start:end], device=device, dtype=dtype,
                encoded_uint8=encoded_uint8,
            )
            produced = projection.stream_forward(clip)
            del clip
            if produced is not None:
                parts.append(produced)
        if not parts:
            raise RuntimeError("LQ projection produced no stream conditions")
        # Concatenate once instead of repeatedly growing a prefix tensor.
        count = len(parts[0])
        if any(len(part) != count for part in parts):
            raise ValueError("LQ projection returned inconsistent layer counts")
        conditions = [
            torch.cat([part[layer] for part in parts], dim=1)
            for layer in range(count)
        ]
        return conditions

    @torch.inference_mode()
    def run(
        self,
        lq_video: torch.Tensor | TemporalVideoStream,
        context: torch.Tensor | None,
        *,
        progress: Callable[[str], None] | None = None,
        segment_writer=None,
        output_frame_limit: int | None = None,
    ) -> RunnerOutput:
        input_stream = lq_video if isinstance(lq_video, TemporalVideoStream) else None
        encoded_uint8 = bool(
            input_stream is not None
            and getattr(input_stream, "encoded_uint8", False)
        )
        if input_stream is not None:
            if self.config.decoder.decode_every == "auto":
                raise ValueError("Iterative input requires numeric decode_every")
            lq_video = input_stream.window(0, 1)
        self._validate_video(lq_video)
        if self.config.num_inference_steps != 1:
            raise ValueError("cached stream inference supports exactly one denoising step")
        source_frames = lq_video.shape[2]
        lq_video, frames = truncate_video_frames(
            lq_video, TEMPORAL_DOWNSAMPLE
        )
        device = torch.device(self.config.device)
        dtype = self._execution_dtype()
        embedded = self._context(context, lq_video.shape[0], device, dtype)
        spatial_windows = (lq_video.shape[-2] // 16 // 8) * (lq_video.shape[-1] // 16 // 8)
        topk = self.config.sparse_topk
        if topk is None:
            topk = int(spatial_windows * spatial_windows * self.config.sparse_topk_ratio) - 1
        offload_decision = choose_stream_cache_offload(
            self.config,
            self.bundle.denoiser,
            lq_video,
            device,
        )
        if progress is not None:
            progress(
                f"KV cache policy: {offload_decision.mode}; "
                f"offload {len(offload_decision.layers)} layers; {offload_decision.reason}"
            )
        offload_layers = frozenset(offload_decision.layers)
        state = StreamState(
            attention_topk=topk,
            attention_cache_blocks=int(self.config.sparse_kv_ratio),
            attention_block_size=self.config.block_size,
            memory_trace=[] if self.config.profile_memory else None,
            ffn_chunk_tokens=self.config.stream_ffn_chunk_tokens,
            attention_block_m=self.config.stream_block_m,
            attention_cache_offload_layers=offload_layers,
            attention_cache_pin_memory=self.config.stream_cache_pin_memory,
            # Reuse the previous layer's pinned host cache when its shape is
            # unchanged; otherwise the pinned allocator retains a fresh full
            # cache set per streaming chunk and exhausts host RAM at 4K.
            reuse_host_cache=True,
            compact_cache=True,
            # Q/K/V are released after window partitioning; this lowers the
            # live workspace during later sparse-mask and attention stages.
            # It does not alter any attention arithmetic or cache contents.
            release_attention_workspaces=True,
            attention_cache_transfer_stream=(
                torch.cuda.Stream(device=device)
                if device.type == "cuda"
                and offload_layers
                and self.config.stream_cache_pin_memory
                else None
            ),
            attention_cache_prefetch_stream=(
                torch.cuda.Stream(device=device)
                if device.type == "cuda"
                and offload_layers
                and self.config.stream_cache_pin_memory
                and bool(getattr(self.config, "stream_prefetch_original_cache", True))
                else None
            ),
        )
        # Retain a diagnostics handle for benchmark tooling. In normal mode
        # this is just the state object that is released at the end of run.
        self._last_state = state
        requested_latents = (frames - 1) // TEMPORAL_DOWNSAMPLE + 1
        chunk_latents = self.config.streaming.chunk_latents
        padded_latents = (
            (requested_latents + chunk_latents - 1) // chunk_latents
        ) * chunk_latents
        # LQ projection consumes four look-ahead pixel frames per latent. The
        # final incomplete region is aligned by repeating the last input frame.
        projection_frames = 1 + padded_latents * TEMPORAL_DOWNSAMPLE
        decoder_frames = padded_latents * TEMPORAL_DOWNSAMPLE - 3
        projection_video = None if input_stream is not None else repeat_last_frame(lq_video, projection_frames)
        decoder_video = None if input_stream is not None else projection_video[:, :, :decoder_frames]
        segment_color = None
        color_config = self.config.color_correction
        if self.config.decoder.decode_every != "auto" and color_config.enabled:
            segment_color = WaveletColorCorrector(
                levels=color_config.levels, chunk_size=color_config.chunk_size
            )
        process_count = padded_latents // chunk_latents
        timesteps = self.bundle.scheduler.timesteps(1, device, dtype)
        timestep = timesteps[0]
        generator = torch.Generator(device=device).manual_seed(self.config.seed)
        outputs = []
        pending_latents = []
        pending_count = 0
        decoded_latent_offset = 0
        decode_limit = self.config.decoder.decode_every
        total_decode_segments = (
            (padded_latents + decode_limit - 1) // decode_limit
            if decode_limit != "auto" and input_stream is None else None
        )
        if decode_limit == "auto":
            decode_limit = None
        projection = self.bundle.denoiser.LQ_proj_in
        projection.clear_cache()
        self.bundle.decoder.reset()
        factor = TEMPORAL_DOWNSAMPLE // self.config.temporal_compression
        gpu_stream = (
            segment_writer is not None
            and bool(getattr(segment_writer, "accepts_cuda_chunks", False))
            and device.type == "cuda"
            and torch.cuda.is_available()
            and factor == 1
        )
        move_dit_weights = not bool(
            getattr(self.config, "stream_decode_keep_denoiser_resident", False)
        )
        keep_decoder_mem_resident = bool(
            getattr(self.config, "stream_decode_keep_decoder_mem_resident", False)
        )
        decode_stream_fn = getattr(self.bundle.decoder, "decode_stream_segment", None)
        sink_supported = bool(
            gpu_stream
            and decode_limit is not None
            and decode_stream_fn is not None
            and _accepts_kwarg(decode_stream_fn, "microstep_sink")
        )
        keep_mem_kwarg = bool(
            keep_decoder_mem_resident
            and decode_stream_fn is not None
            and _accepts_kwarg(decode_stream_fn, "keep_mem_on_device")
        )
        chunks = (
            input_stream.projection_chunks(chunk_latents, TEMPORAL_DOWNSAMPLE)
            if input_stream is not None else (
                (index, projection_video, 0, index + 1 == process_count)
                for index in range(process_count)
            )
        )
        produced_frames = 0
        try:
            for process_index, projection_chunk, frame_offset, last_chunk in chunks:
                conditions = self._project_lq_chunk(
                    projection_chunk,
                    process_index,
                    device=device,
                    dtype=dtype,
                    frame_offset=frame_offset,
                    encoded_uint8=encoded_uint8,
                )
                current = self._stream_noise_chunk(
                    lq_video,
                    chunk_latents,
                    generator=generator,
                    device=device,
                    dtype=dtype,
                )
                # No subsequent chunk can consume this cache. Avoid the final
                # KV gather/copy while preserving the denoiser output exactly.
                state.write_cache = not last_chunk
                prediction = self.bundle.denoiser.forward_stream(
                    current,
                    timestep.expand(current.shape[0]),
                    embedded,
                    layer_conditions=conditions,
                    state=state,
                )
                denoised_chunk = self.bundle.scheduler.step(
                    prediction, timestep, current
                )
                pending_latents.append(denoised_chunk.detach().to("cpu"))
                pending_count += denoised_chunk.shape[2]
                del conditions, current, prediction, denoised_chunk
                if decode_limit is not None and pending_count >= decode_limit and not last_chunk:
                    segment = torch.cat(pending_latents, dim=2)
                    start = max(0, 4 * decoded_latent_offset - 3)
                    stop = 4 * (decoded_latent_offset + segment.shape[2]) - 3
                    decoder_lq = (
                        _LazyReferenceWindow(input_stream, start, stop)
                        if input_stream is not None
                        else decoder_video[:, :, start:stop]
                    )
                    _offload_dit(
                        self.bundle, state, device,
                        move_weights=move_dit_weights,
                    )
                    stream_delivery = None
                    if sink_supported:
                        frame_limit = (
                            max(output_frame_limit - produced_frames, 0)
                            if output_frame_limit is not None else None
                        )
                        stream_delivery = _StreamSegmentDeliverer(
                            segment_color=segment_color,
                            segment_writer=segment_writer,
                            outputs=outputs,
                            device=device,
                            chunk_size=(
                                max(int(getattr(segment_color, "chunk_size", 8)), 1)
                                if segment_color is not None else 8
                            ),
                            frame_limit=frame_limit,
                            encoded_uint8=encoded_uint8,
                        )
                    decode_kwargs = {
                        "first": (decoded_latent_offset == 0),
                        "keep_on_device": gpu_stream,
                        "lq_uint8": encoded_uint8,
                    }
                    if stream_delivery is not None:
                        decode_kwargs["microstep_sink"] = stream_delivery.microstep
                    if keep_mem_kwarg:
                        decode_kwargs["keep_mem_on_device"] = True
                    try:
                        decoded = self.bundle.decoder.decode_stream_segment(
                            segment, decoder_lq, **decode_kwargs
                        )
                        if stream_delivery is not None:
                            stream_delivery.flush()
                    finally:
                        _restore_dit(
                            self.bundle, state, device,
                            move_weights=move_dit_weights,
                        )
                    if stream_delivery is not None:
                        delivered = stream_delivery.delivered_frames
                        del stream_delivery
                        produced_frames += delivered
                        if progress is not None and decode_limit is not None:
                            segment_number = decoded_latent_offset // decode_limit + 1
                            segment_label = str(segment_number)
                            if total_decode_segments is not None:
                                segment_label += f"/{total_decode_segments}"
                            progress(
                                f"Decode segment {segment_label} "
                                f"· {segment.shape[2]} latent · "
                                f"{delivered} output frames"
                            )
                        decoded_latent_offset += segment.shape[2]
                        pending_latents.clear()
                        pending_count = 0
                        if input_stream is not None:
                            input_stream.release_before(stop)
                        del segment, decoded, decoder_lq
                    else:
                        segment_video = decoded.video
                        reference = decoder_lq[:, :, :segment_video.shape[2]]
                        if decode_limit is not None and factor > 1:
                            # LQ groups contain repeated source frames. Select one
                            # directly to preserve the exact color reference.
                            if decoded_latent_offset == 0:
                                segment_video = _merge_segment_groups(
                                    segment_video, factor, first=True,
                                    mode=self.config.temporal_merge,
                                    sigma=self.config.temporal_gaussian_sigma)
                                reference = _merge_segment_groups(
                                    reference, factor, first=True,
                                    mode="first",
                                    sigma=self.config.temporal_gaussian_sigma)
                            else:
                                segment_video = _merge_segment_groups(
                                    segment_video, factor, first=False,
                                    mode=self.config.temporal_merge,
                                    sigma=self.config.temporal_gaussian_sigma)
                                reference = _merge_segment_groups(
                                    reference, factor, first=False,
                                    mode="first",
                                    sigma=self.config.temporal_gaussian_sigma)
                        if output_frame_limit is not None:
                            segment_video = segment_video[:, :, :max(output_frame_limit - produced_frames, 0)]
                        segment_video = _deliver_segment(
                            segment_video, reference, segment_color,
                            segment_writer, outputs, device, gpu_stream,
                            encoded_uint8=encoded_uint8,
                        )
                        produced_frames += segment_video.shape[2]
                        if progress is not None and decode_limit is not None:
                            segment_number = decoded_latent_offset // decode_limit + 1
                            segment_label = str(segment_number)
                            if total_decode_segments is not None:
                                segment_label += f"/{total_decode_segments}"
                            progress(
                                f"Decode segment {segment_label} "
                                f"· {segment.shape[2]} latent · "
                                f"{segment_video.shape[2]} output frames"
                            )
                        decoded_latent_offset += segment.shape[2]
                        pending_latents.clear()
                        pending_count = 0
                        if input_stream is not None:
                            input_stream.release_before(stop)
                        del segment, decoded, decoder_lq, reference, segment_video
                state.chunk_index = process_index + 1
            if input_stream is not None:
                frames = input_stream.expanded_frames
                source_frames = frames
                process_count = state.chunk_index
                requested_latents = (frames - 1) // TEMPORAL_DOWNSAMPLE + 1
                padded_latents = process_count * chunk_latents
                output_frame_limit = (
                    input_stream.source_frames if output_frame_limit is None
                    else min(output_frame_limit, input_stream.source_frames)
                )
                total_decode_segments = (padded_latents + decode_limit - 1) // decode_limit
            # DiT KV is not used by the decoder. Drop all 30 layers before
            # allocating the first VAE tile.
            if state.attention_cache_transfer_stream is not None:
                state.attention_cache_transfer_stream.synchronize()
            if getattr(state, "attention_cache_prefetch_stream", None) is not None:
                state.attention_cache_prefetch_stream.synchronize()
            state.attention_cache.clear()
            state.attention_cache_ready_events.clear()
            projection.clear_cache()
            _release_host_cache()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if progress is not None and decode_limit is None:
                progress("DiT stream inference complete")
            if pending_count:
                segment = torch.cat(pending_latents, dim=2)
                start = max(0, 4 * decoded_latent_offset - 3)
                stop = 4 * (decoded_latent_offset + segment.shape[2]) - 3
                decoder_lq = (
                    _LazyReferenceWindow(input_stream, start, stop)
                    if input_stream is not None
                    else decoder_video[:, :, start:stop]
                )
                stream_delivery = None
                use_final_stream = bool(sink_supported)
                if decode_limit is None:
                    decoded = self.bundle.decoder.decode(
                        segment, lq_video=decoder_video, stream=True,
                    )
                else:
                    _offload_dit(
                        self.bundle, state, device,
                        move_weights=move_dit_weights,
                        drop_cache=True,
                    )
                    if use_final_stream:
                        frame_limit = (
                            max(output_frame_limit - produced_frames, 0)
                            if output_frame_limit is not None else None
                        )
                        stream_delivery = _StreamSegmentDeliverer(
                            segment_color=segment_color,
                            segment_writer=segment_writer,
                            outputs=outputs,
                            device=device,
                            chunk_size=(
                                max(int(getattr(segment_color, "chunk_size", 8)), 1)
                                if segment_color is not None else 8
                            ),
                            frame_limit=frame_limit,
                            encoded_uint8=encoded_uint8,
                        )
                    decode_kwargs = {
                        "first": (decoded_latent_offset == 0),
                        "keep_on_device": gpu_stream,
                        "lq_uint8": encoded_uint8,
                    }
                    if stream_delivery is not None:
                        decode_kwargs["microstep_sink"] = stream_delivery.microstep
                    if keep_mem_kwarg:
                        decode_kwargs["keep_mem_on_device"] = True
                    try:
                        decoded = self.bundle.decoder.decode_stream_segment(
                            segment, decoder_lq, **decode_kwargs
                        )
                        if stream_delivery is not None:
                            stream_delivery.flush()
                    finally:
                        _restore_dit(
                            self.bundle, state, device,
                            move_weights=move_dit_weights,
                        )
                if stream_delivery is not None:
                    delivered = stream_delivery.delivered_frames
                    del stream_delivery
                    produced_frames += delivered
                    if progress is not None and decode_limit is not None:
                        segment_number = decoded_latent_offset // decode_limit + 1
                        progress(
                            f"Decode segment {segment_number}/{total_decode_segments} "
                            f"· {segment.shape[2]} latent · "
                            f"{delivered} output frames"
                        )
                    pending_latents.clear()
                    pending_count = 0
                    if input_stream is not None:
                        input_stream.release_before(stop)
                    del segment, decoded, decoder_lq
                else:
                    segment_video = decoded.video
                    reference = decoder_lq[:, :, :segment_video.shape[2]]
                    if decode_limit is not None and factor > 1:
                        if decoded_latent_offset == 0:
                            segment_video = _merge_segment_groups(segment_video, factor, first=True, mode=self.config.temporal_merge, sigma=self.config.temporal_gaussian_sigma)
                            reference = _merge_segment_groups(reference, factor, first=True, mode="first", sigma=self.config.temporal_gaussian_sigma)
                        else:
                            segment_video = _merge_segment_groups(segment_video, factor, first=False, mode=self.config.temporal_merge, sigma=self.config.temporal_gaussian_sigma)
                            reference = _merge_segment_groups(reference, factor, first=False, mode="first", sigma=self.config.temporal_gaussian_sigma)
                    if output_frame_limit is not None:
                        segment_video = segment_video[:, :, :max(output_frame_limit - produced_frames, 0)]
                    segment_video = _deliver_segment(
                        segment_video, reference, segment_color,
                        segment_writer, outputs, device, gpu_stream,
                        encoded_uint8=encoded_uint8,
                    )
                    produced_frames += segment_video.shape[2]
                    if progress is not None and decode_limit is not None:
                        segment_number = decoded_latent_offset // decode_limit + 1
                        progress(
                            f"Decode segment {segment_number}/{total_decode_segments} "
                            f"· {segment.shape[2]} latent · "
                            f"{segment_video.shape[2]} output frames"
                        )
                    pending_latents.clear()
                    pending_count = 0
                    if input_stream is not None:
                        input_stream.release_before(stop)
                    del segment, decoded, decoder_lq, reference, segment_video
            video = (None if segment_writer is not None else torch.cat(outputs, dim=2))
            outputs.clear()
            if progress is not None:
                progress("TinyDecoder complete")
            if video is not None:
                video = video[:, :, :frames]
        finally:
            # Also release model-owned caches when a chunk or tile raises OOM;
            # empty_cache alone cannot free tensors still referenced here.
            if state.attention_cache_transfer_stream is not None:
                state.attention_cache_transfer_stream.synchronize()
            if getattr(state, "attention_cache_prefetch_stream", None) is not None:
                state.attention_cache_prefetch_stream.synchronize()
            state.attention_cache.clear()
            state.attention_cache_ready_events.clear()
            projection.clear_cache()
            self.bundle.decoder.reset()
            _release_host_cache()
            try:
                from models.attention_backends.sparse import clear_stream_layout_caches
                from models.embeddings import clear_rope_rotation_cache
                clear_stream_layout_caches()
                clear_rope_rotation_cache()
            except Exception:
                pass
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return RunnerOutput(
            video,
            {
                "runner": "stream",
                "decode_every": self.config.decoder.decode_every,
                "input_streaming": input_stream is not None,
                "input_buffer_peak_frames": input_stream.max_buffer_frames if input_stream is not None else projection_frames,
                "chunks": process_count,
                "latent_schedule": f"{chunk_latents}",
                "source_frames": source_frames,
                "input_frames": frames,
                "output_frames": frames,
                "requested_latents": requested_latents,
                "padded_latents": padded_latents,
                "attention_topk": topk,
                "attention_cache_blocks": state.attention_cache_blocks,
                "attention_block_size": state.attention_block_size,
                "attention_cached_temporal_windows": state.attention_cache_blocks,
                "attention_cached_latent_frames": (
                    state.attention_cache_blocks
                    * self.config.sparse_window_size[0]
                ),
                "attention_cache_offload_layers": sorted(
                    state.attention_cache_offload_layers
                ),
                **offload_decision.metadata(),
                "tiny_decoder_execution_mode": getattr(
                    self.bundle.decoder, "last_execution_mode", None
                ),
                "tiny_decoder_auto_fallbacks": getattr(
                    self.bundle.decoder, "last_auto_fallbacks", 0
                ),
            },
        )
