# MAGI-2 / V100 benchmark reproduction

The scripts here are GPU-agnostic measurement helpers for an already configured, **dedicated and idle** MAGI-2 ComfyUI instance. They use Python 3.10+ standard library only (local device telemetry requires Linux `/proc`, `/sys`, and the NVIDIA driver's `libnvidia-ml.so.1`). No weight download, server startup, updates, privileged operation, cache drop, or global interrupt is performed by the benchmark runner. Use the installation and patched-server instructions in the main project documentation first. MAGI-2 model weights remain subject to the upstream MAGI Model Community License; use the benchmark only in accordance with that license.

## Reference workload

- QTIP TCQ 2-bit MAGI-2 transformer, with its matching text encoder, video VAE and audio VAE.
- One clip, 640 × 352, requested 5.0 seconds, 12.5 fps, 65 frames (5.2 seconds); no batch.
- Exact mode, Euler, `magi2_shifted`, video shift 7, audio shift 3, top-k 8, seed 42, default attention, 16 steps without LoRA. This mode does not reduce denoising precision by skipping layers/steps.
- Experts per batch 16, token chunk 512, prefetch/fast grouped MM/direct I/O enabled; decoder tile size 256.
- Optional DMD2 v3 g0042 six-step LoRA, strength 1.0, skip layers `auto`, same seed/prompt/scheduler. This is a fast **quality tradeoff**, not equivalent to the 16-step result. Eight steps are also accepted for a separate LoRA trial.
- The default prompt describes a red fox walking in snow with ambient sound; no music or speech. For a controlled comparison use identical prompt, seed, weights, code/flags, steps, and hardware; change one factor at a time.
- Resume checkpoints are disabled for these benchmarks to avoid extra disk writes and unrelated overhead. Keep the same checkpoint setting across compared runs.

## Cache presets for a 32 GiB V100, ~121 GiB available physical RAM capacity

| Preset | Host cache | GPU cache | Layout / purpose |
|---|---:|---:|---|
| `safe103` (recommended) | 103 GiB | 22 GiB | With final split-residency patch: 6 GPU + 29 RAM expert layers = 35/36. One layer still streams from SSD. Preserves more host headroom for ComfyUI and six-step LoRA. |
| `experimental107` (explicit opt-in) | 107 GiB | 22 GiB | Baseline without split: 6 GPU + 29 RAM = 35/36. With split: 6 GPU + 30 RAM = 36/36 possible, but **not a safe default for the UI or LoRA**. |

The full split layout is derived from actual tensor headers. At 107/22, approximately 19.547 GiB GPU expert weights + 1.752 GiB GPU compressed non-MoE weights = 21.299 GiB; 97.735 GiB RAM expert weights + 8.319 GiB RAM non-MoE = 106.054 GiB. At 103/22 the final partial split can retain ~102.796 GiB host weights. Cache budgets are **not** total process memory or total VRAM: latent activations, temporary unpacked weights, attention scratch, pinned buffers, allocator reservation, decoder and runtime need additional memory.

Reference measurements on one PCIe V100 32 GiB, a host with about 121 GiB RAM, QTIP 2-bit, the optimized SM70 engine, this workload:

- 103/22 split, 35/36 expert layers, warm steady-state disk read about 3.258 GiB per step; min host available 12.53 GiB, min GPU free 2.29 GiB on the measured run.
- 103/22 actual complete UI 16-step generation: 801.57 s, warm step median 42.9 s. Six-step DMD2: 390.64 s, warm step median 42.9 s. The six-step result is a different sampling path, so shorter time alone is not proof of equal quality.
- 107/22 full split physically ran with 36/36 expert layers and near-zero warm disk reads in CLI. A six-step LoRA UI trial crossed the swap-growth threshold. Prefer 103/22 for ordinary UI use; the larger budget is an experimental cache residency target, not a production recommendation.
- Prior 107/22 non-split baseline retained 35/36 expert layers and read about 3.26 GiB per warm step; warm time of ~63.9 s was for an earlier engine build. Do not treat it as an isolated A/B measurement of split residency, because additional kernel optimizations were subsequently made.

These are observations, not performance guarantees. Different kernel revisions, system load, CPU/PCIe bandwidth, SSD, allocator, model geometry or precision can produce different results. Do **not** set 103/22 or 107/22 on a machine with less memory, multi-GPU ambiguity, a larger resolution, longer clips, other GPU processes or multiple clips without redoing memory budgeting.

## 1. Configure the server

Start your isolated patched ComfyUI instance according to the project documentation, with the correct Volta-compatible Triton/CUDA environment. Use an offline model setup and leave the other inference services stopped during a benchmark. Set the cache policy in the **server process environment**, before starting it:

```bash
export MAGI2_SM70_TRITON=1
export MAGI2_SM70_FINITE_GUARD=1
export MAGI2_CACHE_ALL_NONMOE=1
export MAGI2_HOST_RESERVE_GIB=10
export MAGI2_CACHE_NONMOE_VRAM=1       # final split-residency/partial split
```

For the 107/22 non-split control, set `MAGI2_CACHE_NONMOE_VRAM=0` before launching that otherwise identical server. Restart only your dedicated instance between environment configurations, after ensuring its queue is empty. The API cannot change server environment variables; the CLI `--cache-layout` argument is a **recorded label**, not a setting or proof of actual residency. Inspect `[MAGI2-CACHE]` counters for each completed step. Do not try a full 107/22 split before the 103/22 run is healthy.

Use a fresh, dedicated instance for the benchmark and capture its stdout/stderr to a new log file (normal shell redirection when starting your own server). Note the exact server PID from the process you started. Avoid relying on the first matching PID from a system-wide process search. Choose the correct physical NVML GPU index, which may differ from a process's `CUDA_VISIBLE_DEVICES` numbering. Ensure no other job can submit to the queue: the API runner checks that it is empty twice, but does not acquire a global cross-client lock.

## 2. Run the benchmark (from the Linux server)

Use the folder containing the scripts. In the commands below set the values to match your installation: `SERVER` is a reachable address on the isolated local host, `COMFY_PID` is the PID of your server, `SERVER_LOG` is that process's text log. `DISK` is the whole model-storage device name (not `/dev/...` or a partition; determine with `lsblk`). Omit `--disk` if unsure. Do not count both a disk and one of its partitions, or both a stacked virtual device and underlying physical device. These examples use no private environment paths. Set meaningful values before execution.

```bash
SERVER=http://127.0.0.1:8188
GPU_INDEX=0
# Define COMFY_PID, SERVER_LOG, DISK in your shell for your own instance.

python3 -B magi2_benchmark.py --server "$SERVER" \
  --preset safe103 --cache-layout split --pid "$COMFY_PID" --gpu "$GPU_INDEX" \
  --disk "$DISK" --log "$SERVER_LOG" --output results-safe103-16
```

Six-step LoRA (download the author-recommended corrected file separately via the model repository, verify against the repository's published SHA256, retain it alongside the other LoRAs; the exact file name must be present in the loader dropdown):

```bash
python3 -B magi2_benchmark.py --server "$SERVER" \
  --preset safe103 --cache-layout split --steps 6 \
  --lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors \
  --pid "$COMFY_PID" --gpu "$GPU_INDEX" --disk "$DISK" --log "$SERVER_LOG" \
  --output results-safe103-6
```

107/22 baseline and split cache experiment: run each separately, with an idle server restarted under the matching flag described above; use new output directories. Keep all other options and environment identical. Six-step LoRA at 107/22 is **not recommended**. Use 16 steps for comparison.

```bash
python3 -B magi2_benchmark.py --server "$SERVER" \
  --preset experimental107 --experimental --cache-layout baseline \
  --pid "$COMFY_PID" --gpu "$GPU_INDEX" --disk "$DISK" --log "$SERVER_LOG" \
  --output results-107-baseline
# Stop own idle server; relaunch with MAGI2_CACHE_NONMOE_VRAM=1 before next command.
python3 -B magi2_benchmark.py --server "$SERVER" \
  --preset experimental107 --experimental --cache-layout split \
  --pid "$COMFY_PID" --gpu "$GPU_INDEX" --disk "$DISK" --log "$SERVER_LOG" \
  --output results-107-split
```

Other modes:

- `--dry-run` prints the generated native ComfyUI API graph, with no network call or GPU work. This is useful for checking the graph or adapting it to an existing workflow.
- `--remote` measures API completion only from a client machine, with no local GPU/RAM check. **Manually verify server idle state and headroom first.** Do not pass local `--pid`, `--disk` or `--log` with this option. Remote measurement cannot prove GPU residency or physical I/O rate.
- `--poll 2` is the default sampling interval in seconds; closer polling improves time-boundary resolution but does not create historical measurements.
- `--output` must be a new directory. The runner writes `graph.json`, `prompt_id.txt`, `telemetry.jsonl` and `summary.json`. Actual MP4 is saved by ComfyUI under `benchmarks/magi2_...` in its configured output directory. Output file names are reported when returned by the server.
- `--timeout` stops **monitoring only**, not the submitted task. Timeout/disconnection/monitor Ctrl-C does not cancel generation. `prompt_id.txt` helps identify the exact job in ComfyUI.
- `python3 -B test_benchmark.py -v` runs five offline tests against an ephemeral mock API server and synthetic log. No model, actual ComfyUI server, or GPU is accessed by these tests.

## 3. Safety and interpretation

Local preflight requires available host RAM >= requested cache + `--host-reserve` (default/minimum 10 GiB), plus free VRAM >= requested GPU cache + 8 GiB, for this small workload. A dedicated isolated server is still required. During measurement the runner warns if host available drops below 8 GiB, GPU free drops below 1 GiB, or additional swap use exceeds 128 MiB relative to the start. These are conservative warning thresholds, not guarantees against OOM. **Stop only your own generation if memory pressure appears**, using the dedicated instance's queue/UI; this script deliberately never sends the global `/interrupt` endpoint. Do not lower reserve settings to force all experts resident. If pressure occurs at 107/22, use 103/22 or reduce VRAM cache/geometry rather than sacrificing system stability. A successful CLI run does not guarantee UI safety under additional LoRA/decoder memory pressure.

Check `summary.json`:

- `api_wall_seconds`: submission-to-history-completion elapsed time measured by the client, including text encoding/loading/denoising/audio-video decoding/export. It includes polling uncertainty. It is not denoise-only time. Compare cold-step and warm-step separately.
- `steps[]`: source log step timing and cache counters. `last_observed_cache` shows actual cache residency when the server emits `[MAGI2-CACHE] step=...` records. No log, missing cache fields or no matching step lines means unknown, not zero; don't claim all experts resident from budget alone.
- `proc_read_bytes_gib` / `proc_write_bytes_gib` in counter deltas come from Linux PID `read_bytes` / `write_bytes`; `disk_DEVICE.read_bytes_gib` / `write_bytes_gib` are whole-device counters. They are different scopes. Parent/partition double counting and concurrent SSD applications can invalidate attribution. Physical reads are not SSD write endurance/TBW. An OS page-cache hit can reduce physical reads without changing logical model accesses.
- `gpu_point_samples`: sampled NVML rates/counters, including observed `vram_used_bytes`, `vram_free_bytes`, GPU and memory activity, PCIe RX/TX instantaneous kB/s, power in milliwatts, temperature in Celsius when supported. Missing fields mean unavailable. GPU utilization is not achieved Tensor Core throughput, and sampled PCIe rates are not exact cumulative transfer bytes. Sampling may miss short spikes.
- `min_host_available_gib`, `peak_process_rss_gib`, `pressure_warnings`: look at the physical headroom and swap delta before accepting a cache configuration. A model can occupy less than its cache budget but still exhaust memory through transient buffers.
- Validate output with your own playback and, e.g., `ffprobe` if installed. Compare visual/audio content (same prompt/seed); confirm finite frames, expected dimensions, frame count, duration, audio channel count and sample rate. Performance alone is not an adequate quality test.

For isolated manual measurements of a process unrelated to API submission, use the companion standard-library `magi2_metrics.py`:

```bash
python3 -B magi2_metrics.py snapshot --pid "$COMFY_PID" --gpu "$GPU_INDEX" --disk "$DISK"
python3 -B magi2_metrics.py watch --pid "$COMFY_PID" --gpu "$GPU_INDEX" --disk "$DISK" \
  --log "$SERVER_LOG" --output sample.jsonl --interval 1 --until-finish
python3 -B magi2_metrics.py report sample.jsonl
```

The watcher starts from the current EOF by default, so launch it **before** submitting the job. `--until-finish` ends at the denoiser-finished marker, not full video export; use the API runner for end-to-end timing. `--from-start` is appropriate only for a new empty log, because present-day counter reads cannot reconstruct old step measurements.

Keep full server logs, local file paths, generated clips, prompt text, GPU process details and raw telemetry private by default. These helper scripts contain no machine-specific path, credential or server address other than localhost. If sharing reproduced benchmark results, share a summary with sensitive fields removed and report configuration, exact code/weight revisions and whether the test was cold/warm. Do not post private prompts or complete raw logs.
