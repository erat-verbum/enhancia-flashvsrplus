# enhancia-flashvsrplus — Requirements

`enhancia-flashvsrplus` is a Dockerized, single-GPU worker that upscales one video MKV with
FlashVSR+ Turbo and writes a new AV1 10-bit MKV. It detects the active picture, uses the validated
optimized streaming path, preserves all non-video streams and metadata, and enables AV1 film grain
by default. Callers control it over HTTP; a thin CLI exposes the same engine for local,
non-containerized use. It is an internal worker and **never modifies the source MKV**.

## Worker behavior

- **One job at a time.** Jobs run strictly FIFO; new work waits as `queued`. Only one job is
  actively running at a time.
- **Job states:** `queued`, `running`, `paused`, `suspended`, `completed`, `failed`, `cancelled`.
- **Pause and suspend yield at a chunk boundary.** Pause and suspend take effect at the next
  completed work chunk (about 10 minutes with default chunking on the reference GPU for
  4x/4x-3x production geometry). Completed chunks are saved; on resume, at most the in-flight
  chunk is repeated.
- **Pause holds the slot; suspend releases it.** A `paused` job keeps the single worker slot, so
  queued jobs wait. A `suspended` job releases its slot, GPU memory and RAM; queued jobs may run
  while it remains suspended, and resuming it requires a free slot (`409` while another job is
  running or paused).
- **Restart resumes work.** Job records, queue order and checkpoints live in `/state`. After a
  restart, queued jobs stay queued, paused jobs stay paused, suspended jobs stay suspended, and an
  interrupted `running` job resumes from its last completed chunk automatically. Finished records
  are kept until deleted.
- **Cancel cleans up.** Cancelling a `queued` job marks it `cancelled` immediately. Cancelling a
  `running`, `paused` or `suspended` job stops promptly, removes temporary files, checkpoints and
  partial outputs, then marks it `cancelled`.
- **Release memory when not running.** The persistent worker process handles only the HTTP API,
  queue, SQLite state and control; it does not import the model stack or initialize CUDA. Each
  conversion attempt runs in a disposable child process that owns inference, encoding and its
  decoder/encoder subprocesses. On pause, suspend, completion, failure, cancellation, shutdown or
  an empty queue no conversion child remains: it exits and the OS reclaims all model and workflow
  RAM, module/allocator caches, CUDA context and GPU memory. Paused and suspended jobs keep only
  their SQLite record and checkpoints. Resume reloads the model lazily in a new child process;
  reload and kernel initialization time count as part of the resumed run.
- **Safe output.** Final files are verified in the work directory and published atomically. A job
  never overwrites an existing file, and a failed verification or job publishes no partial final
  output and leaves any existing destination untouched.

## State and persistence

SQLite is a good fit here: one embedded file, transactional updates, no extra service, and the
Python standard library already includes it.

- **Job database:** `/state/worker.db` is a SQLite database in WAL mode and the source of truth for
  job records: `parameters`, queue order, state, progress, timestamps and `error`. Every state
  change is a transaction, so API readers never see partial writes.
- **Chunk checkpoints:** Completed encoded chunks and the resume manifest live under
  `/state/checkpoints/<job-id>/`; transient decode, scale and encode files and grain tables live
  under `/state/work/<job-id>/`. The manifest is replaced atomically after each completed chunk and
  records the immutable job identity (source, output, mode, grain preset, pixel handling, geometry
  and layout, frame rate, chunking, seeds and grain-table hash) plus each chunk's SHA-256 digest.
  Completed chunks are verified and reused on resume; mismatches and corrupt chunks are rejected
  rather than silently combined.
- **Startup recovery:** The worker reads SQLite, keeps queued jobs queued, paused jobs paused and
  suspended jobs suspended, resumes interrupted `running` jobs from their last completed chunk,
  discards any incomplete in-flight chunk, and removes orphaned temporary work from terminal jobs.
- **Cleanup:** A worker job that completes, fails or is cancelled removes its checkpoint and work
  files. `DELETE /jobs/{id}` also removes its database row; neither ever touches files in `/output`.
  The direct CLI keeps completed chunks for resume after interruption or verification failure until
  its hidden work directory is deleted.
- **Volume requirement:** `/state` must be a local persistent Docker volume (not a network
  filesystem), with space for in-progress chunks, caches and temporary files (several GiB per
  film).

## Worker control API

The API is shared by all enhancia workers: its job record contains only generic worker fields, while
worker-specific settings stay in the job submission. It listens on port `8080`, uses JSON, and
requires no authentication (internal network only).

| Method   | Path                   | Action                                                       |
| -------- | ---------------------- | ------------------------------------------------------------ |
| `GET`    | `/health`              | Return `200 {"status":"ok"}` when the worker is responsive.  |
| `POST`   | `/jobs`                | Submit a job; return `201` with the job record.              |
| `GET`    | `/jobs`                | List all job records.                                        |
| `GET`    | `/jobs/{id}`           | Return one job record.                                       |
| `POST`   | `/jobs/{id}/pause`     | Pause a `running` job (holding its slot); return record once paused. |
| `POST`   | `/jobs/{id}/suspend`   | Suspend a `running` job, releasing slot/GPU/RAM; return record once `suspended`. |
| `POST`   | `/jobs/{id}/resume`    | Resume a `paused` or `suspended` job from its checkpoint; return its record. |
| `POST`   | `/jobs/{id}/cancel`    | Cancel a `queued`, `running`, `paused` or `suspended` job; return record. |
| `DELETE` | `/jobs/{id}`           | Delete a finished/failed/cancelled record (not its outputs). |

Unknown job IDs return `404`. Invalid transitions (for example pausing a completed job, resuming a
suspended job while another job holds the slot, or deleting an active job) return `409`. Invalid
payloads, options or paths return `400`.

### Job record

Every endpoint that returns a job returns the same worker-agnostic shape:

```json
{
  "id": "job_01J...",
  "parameters": {
    "input": "/input/movie.mkv",
    "output": "/output/movie - Upscaled.mkv",
    "options": { "mode": "4x-3x", "grain_preset": "Classic35", "input_pixels": "native" }
  },
  "state": "running",
  "progress": { "percent": 42, "eta_seconds": 5700 },
  "error": null,
  "created_at": "2026-12-23T12:00:00Z",
  "started_at": "2026-12-23T12:00:03Z",
  "finished_at": null
}
```

| Field                  | Meaning                                                                             |
| ---------------------- | ----------------------------------------------------------------------------------- |
| `id`                   | Opaque unique job identifier.                                                       |
| `parameters`           | Exact submission JSON, persisted and returned unchanged so callers can recover the source MKV, destination and options. |
| `state`                | One of the seven states above.                                                      |
| `progress.percent`     | Overall completion, `0`–`100`. Never decreases; reaches `100` only on `completed`.  |
| `progress.eta_seconds` | Whole seconds remaining while running, or `null` when unknown (queued, paused, suspended, done). |
| `error`                | `null`, or a human-readable message when `state` is `failed`.                       |
| `created_at` / `started_at` / `finished_at` | RFC 3339 UTC timestamps; `null` if not reached.        |

### Submitting a job

```json
POST /jobs
{
  "input": "/input/movie.mkv",
  "output": "/output/movie - Upscaled.mkv",
  "options": {
    "mode": "4x-3x",
    "grain_preset": "Classic35",
    "input_pixels": "native"
  }
}
```

- `input` (required): absolute path to an existing MKV under the read-only `/input` mount. Any
  standard video MKV with one video stream is accepted; audio, subtitle, chapter and attachment
  tracks are optional.
- `output` (optional): absolute `.mkv` path under `/output`, which must not already exist. Defaults
  to `/output/<input stem> - Upscaled.mkv`.
- `options` (required): must include `mode`. Unknown option keys are rejected, and any requested
  output path must not already exist.

| Option          | Default    | Meaning                                                                    |
| --------------- | ---------- | -------------------------------------------------------------------------- |
| `mode`          | required   | Output mode: `2x`, `4x`, `4x-2x` or `4x-3x`.                               |
| `grain_preset`  | `Classic35`| Bundled AV1 FGS preset name (case-insensitive); `None` disables grain.     |
| `input_pixels`  | `native`   | `native` feeds storage active pixels directly to the model without a pre-model display-SAR resample. The initial version supports `native` only; `square` pre-normalization is deferred until after the initial service is built and is rejected as unsupported until then. |

Encoder settings (AV1 10-bit, SVT-AV1 preset/CRF), chunking (default 60 seconds of source per chunk,
128-frame lead-in) and model settings are container configuration, not job options. Media
validation errors fail the job with a readable `error`.

### Direct CLI

The same engine is available directly from the command line for non-containerized local use as
`enhancia-flashvsrplus upscale`. It uses the same media behavior, defaults, options, resumable
chunks, verification and never-overwrite safety as the worker, without requiring the HTTP API or
`/state` service. It prints progress and exits non-zero on failure. Completed chunks are kept in a
hidden work directory beside the output and reused after interruption until deleted; final outputs
are verified before atomic publishing. The former `dvd_upscale.py` script is replaced by this CLI
and no legacy overwrite path remains.

## Upscaling quality and media behavior

- **Explicit mode required.** A job must select `2x`, `4x`, `4x-2x` or `4x-3x`; there is no
  default mode. Missing or invalid mode fails validation.
- **Automatic geometry by default.** Apart from the required mode, a job produces a correct result
  with no per-film config. Display geometry, SAR, active picture and static black bars are detected
  from the source using the validated FlashVSR+ luma-sampling rules. Sources are progressive
  DVD-style MKVs; automatic deinterlacing is not part of this contract.
- **Fixed full-canvas output.** Output canvas dimensions are fixed per mode: `2x` and `4x-2x`
  produce 2048×1152, `4x-3x` produces 3072×1728, and `4x` produces 4096×2304. The detected active
  picture is fitted into the full canvas; static black bars are excluded from model computation and
  restored as clean black bars. Standard cinematic letterbox with active aspect 2.05–2.55 uses the
  validated centered `16:7` crop; other letterbox and pillarbox sources use even-aligned detected
  bounds, and a source with no usable bars uses the full display frame. The anamorphic model layout
  keeps the current production path's `11/16` width model-layout factor; the 4x model grid uses
  256-multiple dimensions and the half-size 2x grid uses 128-multiple dimensions. This is a local
  working-resolution layout, not a FlashVSR+ model requirement (the model accepts arbitrary
  128-multiple spatial sizes).
- **Modes.** `2x` runs the direct half-size 2x model layout; `4x` keeps the full 4x model result;
  `4x-2x` and `4x-3x` run the 4x model and Lanczos-downscale it to the 2x or 3x fixed canvas.
- **Native storage pixels.** The initial worker feeds storage active pixels directly to the model:
  display geometry, SAR, active picture and static black bars are detected from the source, then the
  active crop is mapped to storage pixels and resized once to the model grid without a pre-model
  display-SAR resample. Output remains a square-pixel display canvas, so display-SAR desqueeze
  happens only in the final output scaling stage. The `square` pre-normalization mode is deferred
  until after the initial service is built and is not part of the initial contract.
- **Turbo optimized path only.** Only the FlashVSR+ `turbo` preset and validated optimized streaming
  path are product-supported: BF16 inference, FlashVSR sparse attention via the bundled Triton
  operator with portable PyTorch SDPA fallback (no Block-Sparse-Attention CUDA extension), TinyDecoder
  channels-last execution, GPU wavelet low-frequency color correction, temporal compression 4 and
  `decode_every=64`. No pre-cleaning, deblocking, denoising or alternate upscalers. Runtime
  optimizations preserve validated quality behavior. The upstream generic MP4 inference CLI/Python
  API and the `base`/`v1` presets remain research interfaces outside this worker contract.
- **Fixed AV1 encoding.** Output is one AV1 10-bit `yuv420p10le` video stream, BT.709 limited-range,
  matching the source frame count and nominal frame rate, encoded with SVT-AV1 preset 3, CRF 32,
  `tune=0` and variance boost enabled.
- **Default film grain.** AV1 film grain synthesis is enabled by default with the fixed authored
  `Classic35` preset (Fujifilm Eterna 250D). Other bundled grav1synth presets may be selected, or
  `None` disables grain cleanly. Each chunk uses the preset's steady-state final segment with a
  deterministic nonzero seed advanced consistently across chunk boundaries; the grain preset and
  table hash are part of the resume identity.
- **Stream and metadata preservation.** All non-video streams are copied bit-for-bit in original
  order, preserving language, titles, default/forced flags, audio codecs and subtitles. Chapters,
  attachments and tags are preserved; attached cover-art pictures are treated as attachments rather
  than extra video streams. Source video timing offsets are honored. The source MKV is never
  modified.
- **Automatic verification.** Before publishing, the staged output is checked for AV1 10-bit
  format, expected dimensions, frame count against an independent decoded source frame count from
  `ffprobe`, frame rate, BT.709 limited-range colour tags, preserved non-video streams/metadata and
  film grain parameters when grain is enabled. Publish fsyncs the staged file and destination
  directory before reporting completion. Failure publishes no partial final output and leaves any
  existing destination untouched.

## Testing and fixtures

- **Default code tests.** Run on every pull request and push without a GPU. They are deterministic,
  offline after dependencies are installed, use temporary state/output directories, and cover:
  - geometry and layout: SAR/display math, active-picture crop mapped to storage pixels,
    standard `16:7` cinematic crop, letterbox/pillarbox/full-frame handling, `11/16` model-layout
    sizing, fixed mode canvases and padding, direct storage-pixel input resizing, and rejection of
    the deferred `square` input mode;
  - options and worker lifecycle: required `mode`, `input_pixels` validation, payload validation
    and status codes, FIFO order, pause/suspend/resume/cancel/delete, suspended slot release and
    resume conflicts, SQLite persistence, startup recovery and atomic never-overwrite publishing;
  - chunk resume: completed chunks reused, in-flight work repeated, manifest mismatches rejected
    and stale grain tables removed;
  - frame accounting: independent source frame count verification, exact chunk-boundary completion
    with and without lead-in, and decode shortfall/overshoot rejection without publishing;
  - publisher durability: fsync ordering, cross-device fallback and source-cleanup failures that
    must not turn a published output into a failed job;
  - grain presets: loading, case-insensitive selection, `Classic35` default, `None` disabling and
    chunk-boundary seed continuity;
  - CLI behaviour: option parsing, progress/exit codes and failure paths.
  They may use generated tiny MKVs and stubbed model execution, but must not require real inference
  or the release-asset clip corpus.
- **Media regression tests.** Run real end-to-end CLI/worker jobs with FlashVSR+ Turbo weights on
  short representative clips on a GPU-enabled machine before release (locally or on an optional
  self-hosted runner; standard GitHub-hosted runners have no GPU). They must cover:
  - anamorphic native storage-pixel input, letterboxed/pillarboxed/full-frame sources and all four
    modes (`2x`, `4x`, `4x-2x`, `4x-3x`);
  - default film grain (`Classic35`) and `grain_preset: None`, including grain continuity across a
    chunk boundary;
  - pause, suspend/resume and interruption, verifying completed chunks are reused;
  - stream and metadata preservation with multiple audio tracks, DVD subtitles, chapters,
    attachments (including cover-art `attached_pic` images), forced/default flags and tags;
  - exact checks on codec, pixel format, colour tags, dimensions, frame count, frame rate, stream
    list and grain headers, plus decoded-frame quality against pinned reference metrics with fixed
    tolerances rather than fragile bit-exact container hashes;
  - strict publish safety: verification failure publishes nothing and never overwrites an existing
    output.
  Media regression tests must pass before release; a failure blocks release. Run them locally on
  a GPU-enabled machine against the release commit before publishing a versioned release.
- **Fixtures.** Tiny smoke fixtures may live in the repository or be generated by tests. Larger video
  clips are stored as assets on pinned GitHub releases (under the 2 GiB per-file limit), with URLs
  and checksums recorded in the repository. The fixture-fetch helper downloads only requested assets
  and verifies checksums (caching locally); Actions artifacts are never the source of truth.

## Container and resources

- **Image:** `enhancia-flashvsrplus` contains the code, pinned Python environment, `ffmpeg`,
  `mkvmerge`, `SvtAv1EncApp`, FlashVSR+ Turbo weights, prompt tensor and bundled grain presets. It
  needs no network access at runtime. Build inputs follow the rules below.
- **GPU:** NVIDIA GPU required, with a **24 GB VRAM target** for fully supported 4x/4K operation
  (RTX 4090 / 24 GB class tested). Lower-VRAM GPUs are best-effort and unsupported; there is no
  CPU fallback. Inference GPU memory and workflow RAM are held only while a job is actively
  running. Host RAM should accommodate the workflow's roughly 23 GiB observed peak (32 GiB or more
  recommended).
- **Chunking and yield latency:** Default chunk duration is 60 seconds of source video (about 1,500
  frames at 25 fps plus a 128-frame lead-in, roughly 10 minutes per completed chunk at the measured
  ~2.6 fps on 4x/4x-3x production geometry). Chunk duration and lead-in are configurable for the
  worker and direct CLI; 2x jobs complete chunks faster.
- **Mounts:** `/input` read-only for source MKVs; `/output` read-write for results; `/state`
  read-write local persistent volume for the SQLite database, chunk checkpoints and work files.
- **Ports:** `8080` for the control API. No model server port is exposed.
- **Lifecycle:** `SIGTERM` stops promptly, discards only an in-flight chunk, keeps completed chunks
  and exits cleanly; the next start resumes automatically. Docker health checks use `GET /health`.

## Build reproducibility and artifact availability

The image is built once and runs offline. Builds rely on official package managers and upstream
distribution channels, with versions pinned so a build can be repeated.

- **Official package managers.** Use an official base image (for example NVIDIA CUDA on Ubuntu),
  install OS tools including `ffmpeg` and `mkvtoolnix` with `apt`, build SVT-AV1 from a pinned
  official upstream release source (Ubuntu 24.04's `svt-av1` package is too old for the required
  CLI flags), and install Python dependencies (including the pinned PyTorch CUDA build, Triton and
  the local FlashVSR Triton attention operator) from official indexes with `pip` from a pinned
  requirements setup.
- **Model and presets.** FlashVSR+ Turbo checkpoint files are downloaded into the image during
  build from the pinned upstream Hugging Face repository `ruchangyao/FlashVSR_plus` at revision
  `46b79520946ac67dec94d1566490690953c7debc`, verified against SHA-256 checksums:
  - `TCDecoder.ckpt`: `e224bdcf2f52745cbf4d393ff5374c2ba09e90285d5d19062d2bf63b915b6161`
  - `turbo/dit.safetensors`: `7862b92178176fa3aebc34c6c071daca6b56ab1dddb8e7ff9a01c47f5226ec8b`
  - `turbo/lq_proj_in.safetensors`: `e77b378ae12342eefbb58f924256f362a151b93ce73dd32808fcdaca9c051496`

  The released context tensor `prompt_tensor/posi_prompt.pth` is tracked in the repository
  (SHA-256 `4601107a11e4e11a936a6b79df579e54dbc99872132bf542151f0ffd65b4b1ef`), and the
  MIT-licensed grav1synth grain presets are vendored under `grain_presets/grav1synth/` with their
  license and notice.
- **Upstream relationship.** `README.md` explains that this repository is based on
  `OpenImagingLab/FlashVSR_Plus`, links to the upstream project and records the upstream base
  commit `b515ffc6dba57fdc9ad84c66cadd87d05f27590a`. Upstream generic inference CLI/Python API and
  non-Turbo presets remain upstream research interfaces; this document specifies the worker
  product contract. There is no upstream sync policy.
- **Pinning.** Pin Python package versions, the base image version, the PyTorch/CUDA build,
  upstream release versions or commits, the Hugging Face revision and asset SHA-256 checksums, and
  the FlashVSR Triton operator. Never use `latest` or floating branches at runtime.
- **Production subset only.** Only runtime-required assets are copied into the image; experiment
  outputs, helper scripts, caches and local test artifacts are not included.
- **No runtime downloads.** The running container never fetches code, models, presets or data.

## CI/CD and releases

GitHub Actions runs CI and publishes release images to GitHub Container Registry.

- **Continuous integration.** Every pull request and push runs the default code tests and builds
  the Docker image without pushing it, then starts the built image without a GPU and verifies its
  `/health` endpoint. Media regression tests are a pre-release local/manual check on a GPU-enabled
  machine. A failed default test, build or container health smoke test blocks release.
- **Release pipeline.** Publishing a versioned GitHub release (tag beginning with `v`, e.g.
  `v1.2.3`) triggers a workflow that reruns the default code tests, builds the image from the
  released commit, pushes it to `ghcr.io/<owner>/enhancia-flashvsrplus` with the release tag
  (`v1.2.3`), the bare semver version (`1.2.3`), and `latest` for stable releases, then pulls the
  published image and verifies its `/health` endpoint before updating the release notes. Asset-only
  release tags (`weights-v1`, `fixtures-v1`) do not trigger image publishing. It uses the
  workflow's built-in `GITHUB_TOKEN` with `packages: write`; no personal access token is stored.
- **Platform and runner.** Images are `linux/amd64` for NVIDIA GPUs. Building needs no GPU, but the
  runner needs enough disk for the CUDA base image, baked weights and image layers; use a larger
  GitHub runner or self-hosted builder if the standard runner is too small.
- **Release notes.** Each release names the published image reference and version.

## Non-goals

- Parallel job execution; only one job actively runs at a time, a paused job holds the single
  worker slot, and a suspended job releases the slot for queued work.
- CPU-only execution, alternate upscalers/models, or model preset selection beyond `turbo`.
- The upstream generic MP4 inference CLI/Python API as a product interface, or `base`/`v1`
  presets.
- Automatic deinterlacing, frame-rate conversion, or preserving variable-frame-rate timing; output
  uses the source nominal frame rate and frame count.
- Pre-model square-pixel normalization (`input_pixels=square`) until after the initial service is
  built; the initial version always feeds native storage active pixels.
- Upload/download of media through HTTP; files move through mounted volumes.
- Editing or transcoding source video/audio/subtitle content.
- Custom grain tables beyond the bundled grav1synth presets, arbitrary encoder tuning, or per-film
  model configuration.
- Legacy `dvd_upscale.py` behavior including `--overwrite`, or replacing an existing output file.
- Block-Sparse-Attention CUDA extension builds or alternate attention backend selection.
- Authentication, TLS or multi-tenancy.
