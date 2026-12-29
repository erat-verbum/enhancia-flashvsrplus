# AGENTS.md

Guidance for working in `enhancia-flashvsrplus`. Read `REQUIREMENTS.md` first — it is the
product contract. This file explains the repository structure and how to change it safely.

## Ground rules

- **Never modify a source MKV.** All work reads inputs and atomically publishes new files under
  `/output` (or the direct-CLI output path). Publishing never overwrites an existing destination.
  Source video/audio/subtitle content is never edited.
- **Keep the worker contract generic.** The HTTP API and job record shape in `REQUIREMENTS.md`
  (`id`, `parameters`, `state`, `progress.percent`, `progress.eta_seconds`, `error`, timestamps)
  stay stable and worker-agnostic. Worker-specific settings belong only in submitted `parameters`.
- **State rules are strict.**
  - `/state/worker.db` is SQLite in WAL mode and the source of truth for job records.
  - Completed chunks and the resume manifest live under `/state/checkpoints/<job-id>/`; transient
    decode/scale/encode files and grain tables live under `/state/work/<job-id>/` and are discarded
    on pause/suspend/shutdown/startup. Chunk files are SHA-256 verified on resume.
  - The manifest is replaced atomically after each completed chunk and records the immutable job
    identity (source, output, mode, grain preset, pixel handling, geometry/layout, fps, chunking,
    seeds and grain-table hash). Mismatches are rejected; corrupt/missing tail chunks are discarded
    and recomputed.
  - Completed/failed/cancelled jobs clean up work/checkpoint files; paused, suspended and
    interrupted-running jobs keep checkpoints for resume (transient work files are discarded and
    rebuilt). `DELETE /jobs/{id}` deletes the record and state files, never `/output` files.
- **Job behavior rules.**
  - Exactly one job runs at a time, FIFO.
  - A paused job holds the single slot; queued jobs wait. A suspended job releases the slot and
    GPU/RAM so queued jobs may run; resuming a suspended job requires a free slot (`409` while
    another job is running or paused).
  - Pause and suspend take effect at the next completed work chunk. Cancel and shutdown abort the
    in-flight chunk promptly, remove partial files and terminate encoder/decoder subprocesses;
    previously completed chunks stay until the worker handles cancel/deletion.
  - On pause, suspend, completion, failure, cancellation, shutdown or idle queue, release model
    references, caches and GPU memory, and stop encoder/decoder processes.
  - On startup, interrupted `running` jobs resume from saved chunks, `paused` stays paused,
    `suspended` stays suspended, `queued` stays queued. `SIGTERM` leaves a running job `running`
    for next-start resume.
- **Media behavior rules.**
  - Required `mode` option: `2x`, `4x`, `4x-2x` or `4x-3x`; no default. `grain_preset` defaults to
    `Classic35` (`None` disables); `input_pixels` defaults to `native` and the initial service
    supports only `native` (`square` is deferred and rejected as unsupported).
  - Fixed full output canvases: `2x`/`4x-2x` -> 2048×1152, `4x-3x` -> 3072×1728, `4x` -> 4096×2304.
    Static black bars are excluded from model computation and restored as clean black bars.
  - Geometry uses the validated FlashVSR luma sampling (5 samples, 75th percentile, threshold 3.0),
    standard centered `16:7` crop for cinematic 2.05–2.55 active aspect, even-aligned detected
    bounds for other letterbox/pillarbox, full display frame for no usable bars.
  - Native storage input maps the display active crop to storage pixels and resizes once to the
    model grid (no pre-model SAR resample). The local working-resolution layout keeps the `11/16`
    width model-layout factor; 4x model grids use 256-multiple dimensions and the half-size 2x grid
    uses 128-multiple dimensions. This is not an upstream model requirement (the model accepts
    arbitrary 128-multiple sizes). Output desqueeze happens once in the final AV1 scaling chain.
  - No automatic deinterlacing, frame-rate conversion or model pre-cleaning/denoising. Turbo
    optimized path only: BF16, Triton sparse attention with PyTorch SDPA fallback (no BSA),
    TinyDecoder channels-last, GPU wavelet color correction, temporal compression 4,
    `decode_every=64`, `stream_decode_keep_denoiser_resident=True`.
  - Fixed AV1 encoding: one `yuv420p10le` stream, BT.709 limited-range tags, encoded for both
    grain and no-grain paths by the pinned `SvtAv1EncApp` with preset 3, CRF 32, `tune=0` and
    variance boost enabled. Film grain uses fixed grav1synth presets; default
    `Classic35`; `None` disables; chunk table seeds advance consistently across chunks.
  - Preserve all non-video streams and metadata via `mkvmerge`, including stream order, language,
    titles, default/forced flags, chapters, attachments and tags; honor source video start offset.
  - Verify staged output (codec, pixel format, dimensions, frame count, fps, colour tags, non-video
    streams/metadata, film grain headers) before atomic publish. Failure publishes nothing.
- **Keep upstream diffs small and visible.** This repository is based on
  `OpenImagingLab/FlashVSR_Plus` at upstream base commit
  `b515ffc6dba57fdc9ad84c66cadd87d05f27590a`. Core model/inference modules keep upstream structure;
  product/worker logic lives in `enhancia_flashvsrplus/`. There is no upstream sync policy.
- **Large files live outside git.** The Python package never ships weights or clips. Runtime weights
  are baked into the container during build from Hugging Face `ruchangyao/FlashVSR_plus` at pinned
  revision `46b79520946ac67dec94d1566490690953c7debc` with SHA-256 checks. Regression clips are
  pinned `fixtures-v1` release assets listed in `tests/fixtures/manifest.json` (currently hosted on
  the live `erat-verbum/enhancia-realviformer` `fixtures-v1` release). Never commit `ckpts/` weights,
  downloaded fixtures or outputs.

## Repository map

| Area | Files |
| --- | --- |
| Product contract | `REQUIREMENTS.md` |
| User docs | `README.md` |
| Shared engine | `enhancia_flashvsrplus/pipeline.py`, `media.py`, `frames.py`, `model.py`, `writer.py`, `grain.py`, `checkpoints.py`, `progress.py` |
| Worker lifecycle / queue | `enhancia_flashvsrplus/jobs.py`, `control.py` |
| SQLite + paths/cleanup | `enhancia_flashvsrplus/store.py`, `config.py` |
| HTTP API | `enhancia_flashvsrplus/api.py` |
| CLI (server, direct upscale, client) | `enhancia_flashvsrplus/cli.py`, `__main__.py` |
| Submission validation | `enhancia_flashvsrplus/jobspec.py` |
| Worker converter adapter / isolated child | `enhancia_flashvsrplus/converter.py`, `child.py`, `outcomes.py` |
| Domain errors | `enhancia_flashvsrplus/errors.py` |
| Cache env bootstrap | `enhancia_flashvsrplus/__init__.py` |
| Atomic filesystem helpers | `enhancia_flashvsrplus/utils.py` |
| Upstream model/inference | `inference/`, `models/`, `model_io/`, `flashvsr_plus/` |
| Bundled Triton attention operator | `operators/flashvsr_attn/` |
| Prompt tensor (tracked) | `prompt_tensor/posi_prompt.pth` |
| Grain presets (MIT) | `grain_presets/grav1synth/` |
| Tests + fixture manifest | `tests/`, `tests/fixtures/manifest.json` |
| Container / CI | `Dockerfile`, `.dockerignore`, `.github/workflows/*.yml`, `requirements*.txt` |
| Fixture fetch helper | `scripts/fetch_fixtures.py` |

Local runtime artifacts are expected under ignored paths: `.cache/`, `outputs/`, `ckpts/` local
weights (except `.gitkeep`), `__pycache__/`, `.*.flashvsrplus/` CLI work dirs and downloaded
fixtures. Do not commit them.

## Commands

```bash
# Default code tests (CPU-only; no GPU or fixture corpus required)
python3 -m unittest discover -s tests -t . -v

# Individual suites
python3 -m unittest tests.test_geometry tests.test_grain tests.test_jobspec
python3 -m unittest tests.test_store tests.test_worker tests.test_api tests.test_cli tests.test_converter
python3 -m unittest tests.test_utils tests.test_pipeline tests.test_fixture_manifest

# Direct CLI without container
python3 -m enhancia_flashvsrplus upscale input.mkv -o output.mkv --mode 4x-3x

# Worker server without container
python3 -m enhancia_flashvsrplus serve --host 127.0.0.1 --port 8080

# Media regression (local GPU machine; weights + fixtures required; run before release)
python3 scripts/fetch_fixtures.py
FLASHVSRPLUS_MEDIA_TESTS=1 python3 -m unittest tests.test_media_regression -v

# Build container
docker build -t enhancia-flashvsrplus .
```

The development environment on this machine may not have `torch`/`numpy` on the system Python;
the CLI can re-exec through `FLASHVSRPLUS_PYTHON` or a repository `.venv/bin/python`, and default
tests run with the standard library plus optional numpy. Avoid starting GPU inference while another
long GPU upscale is running.

## Testing conventions

- Use `unittest` (stdlib). Tests live in `tests/test_*.py`; shared helpers are in
  `tests/support.py` (temp config, fake MKV files, `FakeConverter`, `make_submission`, `wait_until`,
  `make_media`).
- Default tests must stay deterministic, offline after dependencies, temporary-directory based and
  GPU-free. They may stub model/runtime/writer/decoder functions, but should test the real pipeline
  chunk loop, manifest/chunk-hash handling, keyframe seek, API and CLI paths. Do not weaken tests to
  make a change pass.
- For worker/API tests inject `FakeConverter` into `JobManager` instead of loading FlashVSR+.
  API tests start a real `ThreadingHTTPServer` on port `0` and use `urllib`.
- Pipeline stub tests patch `pipeline.probe_media`, `pipeline.probe_source_frames`,
  `detect_geometry`, `build_layout`, `_load_runtime`, `_release_runtime`, `_run_inference`,
  `pipeline.frames.ffmpeg_frame_chunks`, `pipeline.AV1Writer`, `pipeline.mux_output` and
  `pipeline.verify_output`; keep those seams intact when refactoring.
- The default API worker runs each conversion attempt in an isolated child process; the persistent
  parent must stay free of torch/CUDA/inference imports. Default tests cover the parent/child
  adapter with a stdlib fake child (`tests/test_converter.py`); injected `FakeConverter` still runs
  in-process for worker/API transition tests. Do not expect parent-side `pipeline` mocks to affect
  the default isolated worker conversion.
- Media regression tests are in `tests/test_media_regression.py` and are skipped unless
  `FLASHVSRPLUS_MEDIA_TESTS=1`. They verify real CLI/worker API jobs, pause/suspend/resume/shutdown resume,
  bit-for-bit non-video stream/attachment preservation (including cover-art `attached_pic`
  attachments), track flags/chapters/tags, native storage geometry, all modes, grain continuity and
  quality metrics against pinned thresholds. Run them locally on a GPU-enabled machine before
  publishing a release; standard GitHub-hosted CI has no GPU. New real failures should get a
  fixture/regression case in `tests/fixtures/manifest.json` and a test assertion.
- `scripts/container_smoke.sh IMAGE` starts an image without a GPU and verifies `/health`; CI and the
  release workflow run it. `scripts/upstream_worker_client_smoke.py` exercises the live worker API
  through the sibling `enhancia` `WorkerClient` during local release verification.
- Fixture manifest checks (`tests/test_fixture_manifest.py`) validate schema and pinned checksums
  without network access, including offline checks of the fetch helper. `scripts/fetch_fixtures.py`
  downloads and verifies assets when needed.

## Change checklist

1. Read the relevant `REQUIREMENTS.md` sections.
2. Make the smallest clean change; keep modules/logic simple (stdlib first: HTTP API, SQLite, CLI
   client have no web framework dependency).
3. Add/update default tests for behavior and edge cases; update media regression manifest/tests
   when media behavior changes.
4. Run `python3 -m unittest discover -s tests -t . -v`.
5. If behavior or the worker contract changes, update `REQUIREMENTS.md` and `README.md` together.
6. Keep Docker/CI artifact versions, weights revision/checksums and fixture URLs/checksums pinned;
   no runtime downloads.
