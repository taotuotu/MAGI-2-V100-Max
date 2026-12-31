# V100 real-hardware benchmark report

Date: 2026-12-30. Single Tesla V100-class PG500-216, SM70, 32 GiB; driver 580.196.07; PCIe Gen3 ×16; 36 physical CPU cores / 72 threads and approximately 121 GiB usable system memory. CUDA toolkit 12.4.131, Torch 2.9.1+cu126, SM7x Triton fork 3.6.0+sm7x.2adbae8bc2 with ComfyUI 0.45.2. Results represent these particular versions and test conditions, not a universal V100 throughput guarantee.

## Test prompt and generation settings

> A red fox walks across fresh snow beside a quiet pine forest at sunrise. Low golden sunlight illuminates the fur and falling snow. Soft wind moves through the pines with gentle crunching footsteps. No music or speech.

MAGI-2 QTIP 2-bit sharded, Exact mode, seed 42, manual cache, 640×352, request 5 seconds at 12.5 fps; 65 frames, output 5.2 seconds; 44.1 kHz stereo. Euler, `magi2_shifted`, video/audio shift 7/3, top-k 8, token chunk 512, batch 1, tile size 256. 16 steps with no LoRA; six steps with DMD2 v3 g0042, strength 1.0, automatic skipped adapter layers. The quality comparison uses identical video settings and seed on the same V100 without the DMD2 adapter.

## Controlled same-input warmed model replay

The replay evaluated one real denoising step from an identical input latent; all runs had 36/36 expert cache residency. This isolates kernel effects from cold loads and cache/budget changes. All active experts and full attention computed; no approximate routing or skipped tokens.

| Kernel path | Elapsed | Video velocity relative L2 vs original | Audio velocity relative L2 |
|---|---:|---:|---:|
| Original | 63.576 s | reference | reference |
| W4 butterfly + QTIP | 59.456 s | 1.688% | 0.536% |
| Attention only | 50.267 s | 2.782% | 0.597% |
| Combined / 16 experts per batch | **42.482 s** | 2.186% | 0.587% |
| Combined / 32 experts per batch | 45.078 s | not selected | not selected |

The selected path is 33.18% lower latency (1.496× throughput). Floating operation order and FP16 quantization rounding affect output; the finite velocities do not imply bit-exactness or universal quality equivalence.

Representative microbenchmarks on the same V100: W4A8 production shape classes (304 matrices / 11 shapes) estimated combined dequantization 5.277→2.931s exact-unpack path→0.514s butterfly path, with a worst relative L2 ~1.56e-5 for reconstructed FP16 weights (99.847% FP16 values bit-identical); QTIP2 16-expert unpack 0.771→0.288ms isolated kernel, 0.343ms in production hook, bit-identical; native attention 478.9→163.7ms at 15,230 tokens, D128, 64 heads / 8 KV groups, relative L2 ~0.0222% vs original; mHC pre 1.66→0.366ms (bit-identical), post 5.77→0.587ms (relative error 1.6e-6). Microbenchmarks cannot be added as if each delta were an end-to-end gain.

## Cache budget experiment (first three 16-step denoising steps)

| Configuration | Residency | Cold step | Warm steps | Warm process physical SSD reads |
|---|---|---:|---:|---:|
| Original 107/22 | 35/36 (6 GPU +29 RAM) |143.1s|66.3 /64.5s|3.258 GiB/step|
| Split-only 107/22 |36/36 (6 GPU +30 RAM)|143.7s|63.8 /63.2s|0 GiB/step|

The split places 1.752 GiB of compressed non-MoE weights in GPU memory. The CLI 107/22 trial had peak system VRAM ~29.956 GiB, minimum available RAM 11.541 GiB, no additional swap, no physical SSD reads in the warm steps. However native UI+LoRA crossed a conservative 128 MiB incremental swap threshold in an earlier 107/22 trial; we deliberately interrupted that test instead of claiming success. Default native Max 103/22 split keeps 35/36 layers (6 GPU +29 RAM) resident, with a physical SSD read of ~3.258 GiB per warm step, and leaves safe memory headroom. Original 103/22 planner would fit only 34/36 layers.

## Full production-style ComfyUI generation

The graph completes encode, denoise, decode, and save using native nodes. The older unoptimized 16-step reference ran with 90/16 caches; the warmed same-input table above is the fairer test of kernel optimization alone. The 4070 Ti SUPER comparison is a real 6-step generation, but uses different hardware and cache budgets; do not interpret it as a controlled GPU architectural comparison.

| Video | Complete wall time | First denoise step | Warm median | RAM min available | GPU min free | Swap growth |
|---|---:|---:|---:|---:|---:|---:|
| V100 Max 6-step |390.64s|122.1s|42.9s|13.27 GiB|2376 MiB|2.625 MiB|
| V100 Max 16-step |801.57s|119.0s|42.9s|12.53 GiB|2344 MiB|1.633 MiB|
| Original V100 16-step |~1236s|—|—|—|—|—|
| RTX 4070 Ti SUPER 6-step |475.54s|—|—|—|—|—|

6-step measurements: per-step `[122.1,44.3,42.7,42.9,42.8,43.0]` seconds; sampled total VRAM peak 29.680 GiB, process RSS peak 108.262 GiB; GPU utilization sample mean 70.9%, peak 100%; process physical reads 146.793 GiB, writes 0 GiB; observed SSD device reads 146.800 GiB, writes 0.0305 GiB.

16-step measurements: `[119.0,44.1,43.0,42.9,42.9,42.9,42.5,42.4,42.7,42.8,43.0,42.5,42.6,42.9,44.1,42.9]` seconds; VRAM peak 29.712 GiB; process RSS peak 108.802 GiB sampled; GPU utilization sample mean 83.3%, peak 100%; process physical reads 173.726 GiB, writes 0.0001 GiB; SSD device reads 173.733 GiB, writes 0.0351 GiB. Bench interval includes cold models and warm reads during the measured denoise stage, not arbitrary system reads from other jobs. SSD physical reads are not SSD write wear.

## Video validation

Three MP4s decode to 65 frames, 640x352, 12.5 FPS, 5.2s, 44.1kHz stereo audio. SHA256 information in `examples/SHA256SUMS` verifies the actual output files. The visual montages use frames 1, 33 and 65. Same-V100 16-step comparison (no LoRA) gave RGB PSNR 23.348dB, RGB MAE 8.563, mean motion 6.571 (original) vs 6.488 (Max), aligned audio correlation 0.99655. Same-seed 4070 vs V100 6-step comparison: PSNR 23.463dB, mean motion 8.846 vs 8.554, audio correlation 0.98704. Cross-device FP rounding differs; these diagnostics only verify the results are sensible, not human perceptual equivalence or a general quality guarantee. Compare the raw MP4s; original SM70 profile remains available for baseline and regression testing.
## INT4 ConvRot follow-up (2026-12-31)

A separate experimental Q4 port completed the matched six-step MAGI-2 video on the same V100 in **745.25 s** vs QTIP2 Max's **390.64 s**. Warm step medians were 101.9 s vs 42.9 s. The Q4 weight payload required streaming 18 of 36 expert layers, with about 109.27 GiB of physical SSD reads per warmed step. The project maintainer judged the Q4 sample visually clearer; this is a subjective single-prompt observation. See [the Q4 benchmark, full resource data and native samples](INT4-CONVROT-BENCHMARK.md). Q4 implementation is not yet part of the published patch set.
