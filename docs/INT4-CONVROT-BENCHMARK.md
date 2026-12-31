# MAGI-2 INT4 ConvRot: single V100 real-hardware experiment

Test date: 2026-12-31. This is a **benchmark and sample update**, not a release of the experimental Q4 implementation. The published installation instructions and patch set still target QTIP2. The tested Q4 port used dedicated signed-INT4 ConvRot decoding and native FP16 grouped MoE kernels on SM70, not the QTIP2 expert decoder.

## Same machine, same seed, same six-step generation settings

- Hardware: Tesla V100-class 32 GiB (SM70), PCIe Gen3 x16, 36 physical CPU cores / 72 logical threads, approximately 121 GiB usable system RAM; CUDA toolkit 12.4.131, PyTorch 2.9.1+cu126, community SM7x Triton and native ComfyUI.
- Q4 weights: [mesmertech/MAGI-2-INT4-ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot/tree/8896fed3ef8ee20b12bc317a4283e4247e6931da), pinned revision, 41 weight shards; 228.04 GiB including metadata. All files were size/hash verified. QTIP2 weights: the existing documented 127.84 GiB sharded model.
- Both: Exact routing, all active experts, full native attention, seed 42, 640×352, requested 5 s, actual 65 frames / 5.2 s at 12.5 fps, native 44.1 kHz stereo; Euler magi2_shifted (video/audio shift 7/3, top-k 8), token chunk 512, batch 1, 16 experts per batch, VAE tile 256, DMD2 v3 g0042 at strength 1.0.
- Prompt: A red fox walks across fresh snow beside a quiet pine forest at sunrise. Low golden sunlight illuminates the fur and falling snow. Soft wind moves through the pines with gentle crunching footsteps. No music or speech.

| Measured metric | QTIP2 Max | INT4 ConvRot |
|---|---:|---:|
| Complete wall time (encode, denoise, decode and save) | **390.64 s (6m31s)** | **745.25 s (12m25s)** |
| First denoise step, cold | 122.1 s | 180.1 s |
| Warm step median | 42.9 s | 101.9 s |
| Host/GPU cache budget | 103/22 GiB | 103/20 GiB |
| Resident expert layers (GPU + RAM) | 35/36 (6 + 29) | 18/36 (3 + 15) |
| Sampled total peak VRAM | 29.680 GiB | 26.868 GiB |
| Sampled peak process RSS | 108.262 GiB | 104.478 GiB |
| Minimum available RAM | 13.27 GiB | 14.626 GiB |
| GPU utilization sample mean | 70.9% | 42.8% |
| Warm-step physical SSD reads | ~3.258 GiB | ~109.27 GiB |
| Process physical reads over measured run | 146.793 GiB | 782.8245 GiB |
| Process physical writes over measured run | 0 GiB (rounded) | 0.0033 GiB |

Q4 step times: `[180.1, 102.3, 100.8, 102.3, 101.8, 101.9]` seconds. Its cold step includes first-use compilation of dedicated kernels. Q4 took 1.91× the QTIP2 end-to-end time, and its median warm step took 2.38× as long. The differing cache budgets/residency reflect the much larger weight payload; this is a practical deployment comparison, not an isolated arithmetic-kernel A/B test. Q4 had 18.211 GiB of expert weights on GPU, 91.055 GiB of experts and 9.017 GiB of non-MoE weights resident on host RAM; the remaining 18 expert layers streamed from SSD. During the measured Q4 warm step, physical SSD read was 109.277 GiB. The sampled SSD device total was 784.1158 GiB reads and 0.1195 GiB writes: physical reads are not equivalent to NAND write wear.

The Q4 video completed without reported CUDA errors, NaNs or safety interruptions. The distinct Q4 16-step configuration has not been tested end to end, and no 16-step runtime is claimed.

## Native video and visual comparison

- [QTIP2 6-step native video](../examples/V100-Max-DMD2-6step.mp4)
- [INT4 ConvRot 6-step native video](../examples/V100-INT4-ConvRot-DMD2-6step.mp4)
- [Frame comparison](../examples/QTIP2-vs-INT4-6step.jpg)
- [Decoded comparison statistics](../examples/QTIP2-vs-INT4-comparison.json)
- [SHA-256 checksums](../examples/SHA256SUMS)

![QTIP2 versus INT4 ConvRot, six steps](../examples/QTIP2-vs-INT4-6step.jpg)

Both videos decoded to 65 frames and stereo audio. The project maintainer visually judged the Q4 example to be clearer. This is a subjective observation on this one prompt/seed, not a general quality ranking: Q4 also produced different framing, motion and fine details. Cross-output RGB PSNR 14.55 dB / MAE 29.4 and zero-lag audio correlation 0.744 describe differences between the generated samples, not a ground-truth reconstruction quality metric.

The experiment uses the MAGI Model Community License Agreement v1.0 and the repository's existing non-commercial research-use terms. No model, LoRA weights, INT4 implementation, private machine configuration or binary kernels are included in this benchmark update.
