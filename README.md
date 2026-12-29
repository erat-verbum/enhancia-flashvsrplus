# enhancia-flashvsrplus

Dockerized single-GPU worker and direct CLI that upscales one video MKV with
[FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus) Turbo and writes a new AV1 10-bit MKV.
It runs one job at a time, supports pause/suspend/resume/cancel (including enhancia-server
preemption), persists jobs and resumable chunk checkpoints in `/state`, preserves all non-video
streams and metadata, enables AV1 film grain by default, feeds native anamorphic storage active
pixels directly to the model, and **never modifies the source MKV or overwrites an existing output**.

- Product contract: [`REQUIREMENTS.md`](REQUIREMENTS.md)
- Contributor / agent guide: [`AGENTS.md`](AGENTS.md)

## Upstream relationship

This repository is based on
[`OpenImagingLab/FlashVSR_Plus`](https://github.com/OpenImagingLab/FlashVSR_Plus) at upstream base
commit `b515ffc6dba57fdc9ad84c66cadd87d05f27590a`. The upstream model/inference code remains in
`inference/`, `models/`, `model_io/` and `flashvsr_plus/`; the product engine and worker live in
`enhancia_flashvsrplus/`. Upstream's generic MP4 inference CLI/Python API and the `base`/`v1`
presets remain upstream research interfaces, outside this worker contract. `dvd_upscale.py` has
been replaced by the `enhancia-flashvsrplus upscale` CLI; there is no legacy overwrite path or
`--overwrite` option. There is no upstream sync policy.

## Run the worker

```bash
docker build -t enhancia-flashvsrplus .
docker run --gpus all -p 8080:8080 \
  -v /path/to/movies:/input:ro \
  -v /path/to/results:/output \
  -v flashvsrplus-state:/state \
  enhancia-flashvsrplus
```

The image contains the code, pinned Python/PyTorch CUDA environment, `ffmpeg`, `mkvtoolnix` /
`SvtAv1EncApp`, FlashVSR+ Turbo weights, the prompt tensor and bundled grav1synth grain presets. It
needs no network access at runtime. An NVIDIA GPU is required, with a **24 GB VRAM target** for
fully supported 4x/4K operation (RTX 4090 / 24 GB class tested); lower-VRAM GPUs are best-effort and
unsupported, and there is no CPU fallback. Host RAM should accommodate the roughly 23 GiB observed
peak (32 GiB or more recommended). Model memory and workflow buffers are released whenever no job
is actively upscaling: each conversion attempt runs in a disposable child process, so when it exits
the OS reclaims its RAM, model/module caches, CUDA context and VRAM, leaving only the lightweight
API/SQLite worker process.

Defaults: API on `0.0.0.0:8080`; inputs under `/input` (read-only); outputs under `/output`; SQLite
database, completed chunk checkpoints and transient work files under `/state` (a local persistent
Docker volume, not a network filesystem). Chunking defaults to 60 seconds of source per chunk with a
128-frame lead-in; both are configurable for the worker and direct CLI.

Docker build assumptions:

- FlashVSR+ Turbo weights are downloaded into the image during build from Hugging Face
  `ruchangyao/FlashVSR_plus` at pinned revision
  `46b79520946ac67dec94d1566490690953c7debc`, verified against SHA-256 checksums for
  `TCDecoder.ckpt`, `turbo/dit.safetensors` and `turbo/lq_proj_in.safetensors`.
- `prompt_tensor/posi_prompt.pth` is tracked in the repository and verified during build.
- `ffmpeg` and `mkvtoolnix` come from Ubuntu `apt` packages. `SvtAv1EncApp` is built from the pinned
  upstream SVT-AV1 `v4.3.0` source archive (SHA-256
  `687da7bc19b7f1bc8a18325d4ce2a468ecb41e3e59a807a5bd3393c537c95363`) and is used for both grain
  and no-grain AV1 encoding; Ubuntu 24.04's `svt-av1` package is too old for the required
  `--fgs-table`/variance-boost behavior and FGS table seeds. SVT-AV1 4.3 honors per-chunk FGS seeds.
- Python dependencies are pinned in `requirements.txt` for Python 3.12 with the CUDA 12.6 PyTorch
  build and installed from the official PyPI and PyTorch indexes. The bundled FlashVSR Triton
  attention operator under `operators/flashvsr_attn/` is installed during the build; PyTorch SDPA is
  the fallback. Block-Sparse-Attention CUDA extensions are not built or required.

## Control API

```bash
curl http://localhost:8080/health

curl -X POST http://localhost:8080/jobs \
  -H 'Content-Type: application/json' \
  -d '{"input":"/input/movie.mkv","options":{"mode":"4x-3x"}}'

curl http://localhost:8080/jobs
curl http://localhost:8080/jobs/<job-id>
curl -X POST http://localhost:8080/jobs/<job-id>/pause
curl -X POST http://localhost:8080/jobs/<job-id>/suspend
curl -X POST http://localhost:8080/jobs/<job-id>/resume
curl -X POST http://localhost:8080/jobs/<job-id>/cancel
curl -X DELETE http://localhost:8080/jobs/<job-id>
```

`pause` yields at the next chunk boundary but holds the single worker slot. The conversion child
exits, releasing GPU memory and RAM. `suspend` yields at the same boundary and releases the slot,
GPU memory and RAM while keeping checkpoints (`state: suspended`); queued jobs may run until the
suspended job is resumed with a free slot. `resume` starts a new conversion child for a `paused` or
`suspended` job; `cancel` works on `queued`, `running`, `paused` and `suspended` jobs.

A job writes `/output/<input stem> - Upscaled.mkv` by default. `options` is required and must
include `mode`:

| Option | Default | Meaning |
| --- | --- | --- |
| `mode` | **required** | Output mode: `2x`, `4x`, `4x-2x` or `4x-3x`. |
| `grain_preset` | `Classic35` | Bundled AV1 FGS preset name (case-insensitive); `None` disables grain. |
| `input_pixels` | `native` | Initial service supports `native` only: storage active pixels are fed directly to the model without a pre-model display-SAR resample. `square` is deferred and rejected as unsupported. |

Unknown job IDs return `404`, invalid state transitions return `409`, and malformed
payloads/options/paths return `400`. See `REQUIREMENTS.md` for the full job record and media
behaviour contract.

### Thin API client

The image ships `enhancia-flashvsrplus`, a thin JSON client for the local API:

```bash
enhancia-flashvsrplus --url http://127.0.0.1:8080 submit "/input/movie.mkv" --mode 4x-3x
enhancia-flashvsrplus list
enhancia-flashvsrplus status <job-id>
enhancia-flashvsrplus pause <job-id>
enhancia-flashvsrplus suspend <job-id>
enhancia-flashvsrplus resume <job-id>
enhancia-flashvsrplus cancel <job-id>
enhancia-flashvsrplus delete <job-id>
```

`python3 -m enhancia_flashvsrplus serve` starts the worker and API (the container default).

## Direct CLI (no container or API)

The same engine is available locally without a worker or `/state` service:

```bash
python3 -m enhancia_flashvsrplus upscale "/path/to/input.mkv" \
  -o "/path/to/output.mkv" --mode 4x-3x --grain-preset Classic35 --input-pixels native
```

- `--mode` is required; there is no default mode.
- Output defaults to `<input stem> - Upscaled.mkv` beside the input; an existing output is never
  overwritten and `--overwrite` does not exist.
- Completed chunks are kept in a hidden `.<output stem>.flashvsrplus/` work directory beside the
  output and reused after interruption; delete that directory to start over.
- `--grain-preset None` disables grain. `--chunk-seconds` and `--lead-in-frames` override the
  configured chunk duration and lead-in.
- Media behaviour matches the worker: geometry detection, fixed full-canvas output, native storage
  active-pixel input, Turbo optimized path, AV1 encoding settings, stream/metadata preservation,
  verification before atomic publish and never-overwrite safety.

On a development machine without a GPU-enabled default Python, the CLI can re-exec through
`FLASHVSRPLUS_PYTHON` or a repository `.venv/bin/python` when present.

### Configuration

Container paths match the mounts above. Environment overrides:

| Variable | Default |
| --- | --- |
| `WORKER_HOST`, `WORKER_PORT` | `0.0.0.0`, `8080` |
| `WORKER_URL` | `http://127.0.0.1:8080` (CLI client) |
| `WORKER_INPUT_DIR`, `WORKER_OUTPUT_DIR`, `WORKER_STATE_DIR` | `/input`, `/output`, `/state` |
| `FLASHVSRPLUS_MODEL_ROOT` | repository root containing `ckpts/` and `prompt_tensor/` |
| `FLASHVSRPLUS_GRAIN_DIR` | `grain_presets/grav1synth` |
| `FLASHVSRPLUS_CACHE_DIR` | `.cache` locally, `/state/cache` in the container |
| `FLASHVSRPLUS_PYTHON` | optional interpreter used by CLI re-exec (otherwise `.venv/bin/python`) |
| `FLASHVSRPLUS_DEVICE` | `cuda:0` |
| `FLASHVSRPLUS_CHUNK_SECONDS`, `FLASHVSRPLUS_LEAD_IN_FRAMES` | `60`, `128` |

## Output modes and media behaviour

- Fixed full output canvas: `2x` and `4x-2x` produce 2048×1152, `4x-3x` produces 3072×1728, and
  `4x` produces 4096×2304. The detected active picture is fitted into the full canvas; static black
  bars are excluded from model computation and restored as clean black bars.
- Automatic geometry uses the validated FlashVSR luma sampling rules: standard cinematic letterbox
  with active aspect 2.05–2.55 uses the centered `16:7` crop, other letterbox/pillarbox sources use
  even-aligned detected bounds, and a source with no usable bars uses the full display frame.
- Native storage input: the active crop is mapped from display geometry to storage pixels and
  resized once to the model grid, then display-SAR desqueeze happens once in the final AV1 scaling
  chain. The local working-resolution layout keeps the `11/16` width model-layout factor; 4x model
  grids use 256-multiple dimensions and the half-size 2x grid uses 128-multiple dimensions. This is
  a local layout choice, not a FlashVSR+ model requirement.
- Turbo optimized path only: BF16 inference, hosted FlashVSR sparse attention via the bundled Triton
  operator with PyTorch SDPA fallback (no BSA), TinyDecoder channels-last, GPU wavelet color
  correction, temporal compression 4, `decode_every=64`.
- Fixed AV1 encoding: one `yuv420p10le` video stream, BT.709 limited-range tags, matching source
  frame count and nominal frame rate, SVT-AV1 preset 3, CRF 32, `tune=0`, variance boost enabled.
- Film grain synthesis is enabled by default with the fixed grav1synth `Classic35` preset. Other
  bundled presets can be selected case-insensitively, or `None` disables grain. Each chunk uses the
  preset's steady-state final segment with a deterministic nonzero seed advanced consistently across
  chunk boundaries; the preset and table hash are part of the resume identity (`grain_presets/grav1synth/`
  contains the MIT-licensed presets, license and notice).
- All non-video streams are copied bit-for-bit in original order, preserving language, titles,
  default/forced flags, audio codecs and subtitles. Chapters, attachments and tags are preserved
  (cover-art `attached_pic` images are treated as attachments, not extra video streams); source
  video timing offsets are honored.
- Before publishing, staged output is verified for AV1 10-bit format, expected dimensions, frame
  count against an independent decoded source frame count from `ffprobe`, frame rate, BT.709
  limited-range colour tags, preserved non-video streams/metadata and film grain parameters when
  grain is enabled. Publish fsyncs the staged file and destination directory before reporting
  completion. Failure publishes nothing and leaves any existing destination untouched.
- No automatic deinterlacing, frame-rate conversion or pre-cleaning/denoising is part of this
  contract.

## Tests and fixtures

Default code tests are CPU-only, deterministic, offline after dependencies, and use temporary
directories:

```bash
python3 -m pip install -r requirements-test.txt
python3 -m unittest discover -s tests -t . -v
```

They cover geometry/native storage mapping/layout math, cover-art/attached-picture media probes,
independent source frame-count accounting and chunk-boundary edge cases, grain presets and chunk
seeds, submission validation (including deferred `square` rejection), SQLite persistence, FIFO worker
lifecycle/pause/suspend/resume/cancel/recovery, HTTP API and CLI paths, fsync-ordered atomic
never-overwrite publishing, chunk-resume manifests/chunk hashes and stale temp cleanup, keyframe seek,
metadata verification, and fixture fetch HTTP/checksum verification with stubbed execution.

Real GPU media regression tests are opt-in and must be run locally on a GPU-enabled machine before
publishing a release (or on an optional self-hosted runner). Standard GitHub-hosted runners have no
GPU. The machine needs a CUDA GPU, PyTorch/torch dependencies from `requirements.txt`,
`ffmpeg`/`ffprobe`, `mkvmerge`/`mkvextract`, a compatible `SvtAv1EncApp`, the pinned weights under `ckpts/` and
`prompt_tensor/`, and the pinned fixtures:

```bash
python3 scripts/fetch_fixtures.py
FLASHVSRPLUS_MEDIA_TESTS=1 python3 -m unittest tests.test_media_regression -v
```

Fixtures default to `.cache/fixtures` (or `FLASHVSRPLUS_FIXTURE_DIR`); `scripts/fetch_fixtures.py`
uses the same environment default and accepts `--dest DIR`, `--asset NAME` and `--check` (offline
verification). The curated clips are stored as pinned GitHub Release assets on tag `fixtures-v1`
(currently hosted on the `erat-verbum/enhancia-realviformer` release); URLs, sizes and SHA-256
checksums are recorded in [`tests/fixtures/manifest.json`](tests/fixtures/manifest.json). The helper
fetches only requested assets and verifies checksums. GitHub Actions artifacts are never the source
of truth for fixtures or weights.

The GPU suite covers real CLI and worker API jobs, anamorphic native storage-pixel input,
letterboxed/pillarboxed/full-frame sources, all four modes, default grain and `None`, grain seed
continuity across chunks, pause/suspend/resume/shutdown chunk reuse, bit-for-bit non-video stream and
attachment preservation (including cover-art `attached_pic` attachments), forced/default flags,
chapters and Unicode tags, strict publish safety and decoded-frame PSNR/SSIM against pinned
thresholds.

An upstream `WorkerClient` protocol smoke check is available for local release verification with
the sibling `enhancia` checkout:

```bash
../enhancia/.venv/bin/python scripts/upstream_worker_client_smoke.py --enhancia-root ../enhancia
```

## Development and releases

CI runs default code tests, a non-pushing Docker build and a CPU-only container `/health` smoke
test on every pull request and push. For a versioned release (tag beginning with `v`, e.g. `v1.2.3`),
run the local GPU media regression suite at the release commit first (a draft release does not
trigger workflows until published), then publish. The release workflow reruns default tests, builds
and pushes `ghcr.io/<owner>/enhancia-flashvsrplus` with the release tag (`v1.2.3`), bare semver
(`1.2.3`), and `latest` for stable releases using the workflow's `GITHUB_TOKEN` with
`packages: write`, pulls the published image and verifies its `/health` endpoint, then adds the image
references and version to the release notes. Asset-only release tags (`weights-v1`, `fixtures-v1`)
do not trigger image publishing.

## Layout

```
enhancia_flashvsrplus/
  api.py          HTTP control API (stdlib ThreadingHTTPServer)
  cli.py          worker server, direct local upscale and thin API client
  config.py       environment/container paths
  control.py      cooperative pause/suspend/cancel/shutdown flags
  converter.py    worker adapter for one persisted job
  errors.py       domain validation/conflict/not-found errors
  checkpoints.py  resumable chunk manifest and hash-checked completed chunks
  frames.py       ffmpeg storage-crop decode, one-pass resize, keyframe seek and prefetch
  grain.py        grav1synth preset parsing and chunk grain tables
  jobs.py         single-worker FIFO manager and startup recovery
  jobspec.py      payload/path/option validation and defaults
  media.py        ffprobe metadata, luma geometry, native storage crop and layout math
  model.py        FlashVSR+ Turbo runtime loading/release and streaming inference
  pipeline.py     shared resumable upscale/mux/verify/publish engine
  progress.py     terminal timeline and progress callback
  store.py        SQLite WAL job store and per-job paths
  utils.py        atomic JSON/file publishing helpers
  writer.py       streaming SVT-AV1 chunk encoder
inference/        upstream FlashVSR+ inference pipeline and presets
models/           upstream DiT, attention, conditioning and VAE code
model_io/         upstream checkpoint loading helpers
flashvsr_plus/    upstream public package namespace
operators/        bundled FlashVSR Triton sparse-attention operator
prompt_tensor/    released context tensor
grain_presets/    vendored MIT grav1synth presets, license and notice
tests/            unittest suites and fixture manifest
scripts/          fixture fetch, container health and upstream WorkerClient smoke helpers
Dockerfile        CUDA/Ubuntu image build with pinned dependencies and verified weights/encoders
.github/workflows/  CI build/tests and release image publishing
```

## License and third-party notices

Repository code is Apache-2.0 (see `LICENSE`); upstream FlashVSR+ code retains its upstream license
and copyright. The bundled grav1synth grain presets retain their own MIT license and notice under
`grain_presets/grav1synth/`.
