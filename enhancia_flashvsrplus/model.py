"""FlashVSR+ Turbo runtime loading, release and streaming chunk inference."""
from __future__ import annotations

import gc
from dataclasses import dataclass, field
from pathlib import Path

from .errors import ChunkAborted
from .media import Layout

BASE_SEED = 1
NOISE_SEED_POLICY = "per-chunk-sha256-v1"
TEMPORAL_COMPRESSION = 4
DECODE_EVERY = 64


@dataclass
class ModelRuntime:
    pipeline: object
    device: object
    model_root: Path
    info: dict = field(default_factory=dict)
    abort_check: object | None = None
    original_forward: object | None = None
    original_decode_video: object | None = None


def _attention_kernel(device: str) -> str:
    """Use bundled Triton sparse attention, falling back to portable SDPA."""
    from inference.hardware import detect_hardware

    try:
        capabilities = detect_hardware(device)
        if capabilities.cuda and capabilities.supports("triton_block_sparse"):
            import flashvsr_attn  # noqa: F401

            return "triton_block_sparse"
    except Exception:
        pass
    return "sdpa"


def create_runtime(
    model_root: Path,
    layout: Layout,
    device_name: str = "cuda:0",
    *,
    seed: int = BASE_SEED,
) -> tuple[ModelRuntime, dict]:
    """Load the Turbo pipeline and install prompt abort checks."""
    import torch
    from inference import build_inference_pipeline
    from inference.config import HYBRID_B25_ORIGINAL_LAYERS
    from inference.presets import model_paths_for_mode, stream_config_for_mode

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available; FlashVSR+ requires an NVIDIA GPU"
        )
    target = torch.device(device_name)
    if target.type != "cuda":
        raise RuntimeError("FlashVSR+ requires a CUDA device (no CPU fallback)")

    model_root = Path(model_root).resolve()
    attn_kernel = _attention_kernel(device_name)
    config = stream_config_for_mode(
        "turbo",
        device=device_name,
        seed=int(seed),
        decode_every=DECODE_EVERY,
        tiny_decoder_mode="auto",
        color_correction=True,
        color_correction_chunk_size=8,
        temporal_compression=TEMPORAL_COMPRESSION,
        attn_kernel=attn_kernel,
    )
    config.stream_cache_pin_memory = True
    config.stream_ffn_chunk_tokens = None
    spatial_blocks = (layout.model_h // 128) * (layout.model_w // 128)
    # Prefetching one original-layer KV cache is a win at the standard
    # letterbox geometry, but can push larger full-frame grids past 24 GB.
    config.stream_prefetch_original_cache = spatial_blocks <= 330
    config.sparse_kv_ratio = 3.0
    config.stream_cache_offload_mode = "always"
    if layout.model_scale == 4:
        config.stream_cache_offload_layers = tuple(HYBRID_B25_ORIGINAL_LAYERS)
        config.stream_decode_keep_denoiser_resident = True
    else:
        config.stream_cache_offload_layers = ()
        config.stream_cache_offload_mode = "auto"
        # The 2x model is much smaller; keeping it resident while TinyDecoder
        # runs avoids moving weights off-GPU and is required across chunks.
        config.stream_decode_keep_denoiser_resident = True

    paths = model_paths_for_mode(model_root, "turbo")
    pipeline = build_inference_pipeline(config, paths)
    if target.type == "cuda":
        torch.cuda.synchronize(target)

    runtime = ModelRuntime(
        pipeline=pipeline,
        device=target,
        model_root=model_root,
        info={
            "attn_kernel": attn_kernel,
            "decode_every": DECODE_EVERY,
            "temporal_compression": TEMPORAL_COMPRESSION,
            "offload_layers": len(config.stream_cache_offload_layers),
        },
    )
    denoiser = pipeline.bundle.denoiser
    runtime.original_forward = denoiser.forward_stream
    original_forward = runtime.original_forward

    def guarded_forward(*args, **kwargs):
        check = runtime.abort_check
        if check is not None and check():
            raise ChunkAborted()
        return original_forward(*args, **kwargs)

    denoiser.forward_stream = guarded_forward
    module = pipeline.bundle.decoder.module
    runtime.original_decode_video = module.decode_video
    original_decode_video = runtime.original_decode_video

    def guarded_decode_video(*args, **kwargs):
        check = runtime.abort_check
        if check is not None and check():
            raise ChunkAborted()
        return original_decode_video(*args, **kwargs)

    module.decode_video = guarded_decode_video
    return runtime, dict(runtime.info)


def release_runtime(runtime: ModelRuntime | None) -> None:
    """Drop model/cache references and free cached GPU memory."""
    if runtime is None:
        return
    pipeline = runtime.pipeline
    denoiser = None
    module = None
    try:
        if pipeline is not None:
            denoiser = pipeline.bundle.denoiser
            if runtime.original_forward is not None:
                denoiser.forward_stream = runtime.original_forward
            module = pipeline.bundle.decoder.module
            if runtime.original_decode_video is not None:
                module.decode_video = runtime.original_decode_video
            try:
                pipeline.bundle.decoder.reset()
            except Exception:
                pass
            try:
                pipeline.runner._last_state = None
            except Exception:
                pass
    except Exception:
        pass
    runtime.abort_check = None
    runtime.original_forward = None
    runtime.original_decode_video = None
    runtime.pipeline = None
    device = runtime.device
    # Drop every local strong reference before collecting/caching cleanup.
    pipeline = None
    denoiser = None
    module = None
    device_type = getattr(device, "type", None)
    try:
        import torch

        if device_type == "cuda":
            torch.cuda.synchronize(device)
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if device_type == "cuda":
            torch.cuda.empty_cache()
        host_empty = getattr(torch._C, "_host_emptyCache", None)
        if host_empty is not None:
            try:
                host_empty()
            except Exception:
                pass
    except Exception:
        pass


def run_chunk_inference(
    runtime: ModelRuntime,
    chunks,
    writer,
    *,
    chunk_seed: int,
    abort_check=None,
    progress=None,
) -> None:
    """Run one resumable chunk through the optimized FlashVSR+ stream path."""
    from inference.preprocessing import Uint8TemporalVideoStream

    pipeline = runtime.pipeline
    if pipeline is None:
        raise RuntimeError("FlashVSR+ model runtime is not loaded")
    pipeline.config.seed = int(chunk_seed)
    runtime.abort_check = abort_check
    input_stream = Uint8TemporalVideoStream(
        iter(chunks), TEMPORAL_COMPRESSION, TEMPORAL_COMPRESSION
    )

    def safe_progress(message: str) -> None:
        if abort_check is not None and abort_check():
            raise ChunkAborted()
        if progress is not None:
            progress(message)

    try:
        pipeline.runner.run(
            input_stream,
            None,
            progress=safe_progress,
            segment_writer=writer,
            output_frame_limit=None,
        )
    finally:
        runtime.abort_check = None
        try:
            input_stream.close()
        except Exception:
            pass
