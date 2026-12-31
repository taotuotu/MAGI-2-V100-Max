# MAGI-2 V100 Max

**Experimental, unofficial SM70/Volta performance and compatibility patch set for MAGI-2-ComfyUI.** It runs the community QTIP 2-bit MAGI-2 model on a single 32 GiB Tesla V100 with large host RAM, and supports both standard 16-step and DMD2 6-step native ComfyUI workflows.

**License / permitted use:** This is a free, non-commercial research derivative of Sand AI's MAGI-2 and Alisson Anjos' MAGI-2-ComfyUI. It is **source-available under the MAGI Model Community License Agreement v1.0, not OSI open source**. Use, redistribution, generated outputs and model training are subject to the [complete license](LICENSE), including commercial-use restrictions (Section III), restrictions on developing other AI models (Section V), and Annex 1 Acceptable Use Policy. Commercial use requires separate written authorization from Sand AI. No model weights, LoRA weights, proprietary binaries, or private machine configurations are included. This is not affiliated with or endorsed by Sand AI. See [NOTICE](NOTICE) and [MODIFICATIONS](MODIFICATIONS.md).

## Results | 实测结果

All numbers are **measured on actual hardware** (not simulated). QTIP 2-bit Exact mode, 640×352, 5.2 s, 65 frames, 12.5 fps, native 44.1 kHz stereo audio, seed 42.

| Test | Reference | V100 Max | Improvement |
|---|---:|---:|---:|
| Controlled warmed 16-step replay (same input/cache) | 63.576 s | 42.482 s | **1.496×** throughput |
| Full 16-step generation, no LoRA | ~20m36s (older 90/16 cache) | **13m22s** | ~35% less elapsed time |
| Full DMD2 6-step generation | RTX 4070 Ti SUPER: 7m56s | **6m31s** | ~18% less elapsed time (different hardware/cache) |

The 16-step generation preserves the step count and uses all routed experts, full attention and ordinary Euler scheduling. The 6-step run uses a separately acquired distilled DMD2 adapter, not arbitrary step skipping. Quantized weights remain unchanged. Optimized kernels can change floating-point rounding and resulting pixels; **the optimized path is not bit-exact**. The original SM70 kernel profile is selectable for comparison.

### Actual test videos (download / play)

| Output | File | Runtime |
|---|---|---:|
| V100 Max, 6 steps, DMD2 v3 | [MP4](examples/V100-Max-DMD2-6step.mp4) | 390.64 s |
| V100 Max, 16 steps, no LoRA | [MP4](examples/V100-Max-16step.mp4) | 801.57 s |
| V100 original, 16 steps, no LoRA | [MP4](examples/V100-Original-16step.mp4) | ~20m36s |

All clips were generated with an original snow-fox test prompt. These are non-commercial research examples, not official Sand AI videos. All three files have 65 video frames and native stereo audio; see [checksums](examples/SHA256SUMS) and [benchmark details](docs/BENCHMARKS.md).

**Same V100 / same seed / no LoRA** — reference above, Max below; frames 1, 33, 65. Pose, scene, motion direction and lighting are broadly consistent, while small fur/snow/foliage details differ. This is a visual sanity check, not a guarantee of identical quality on all prompts.

![Original vs Max, 16 steps](examples/16step-original-vs-Max.jpg)

### INT4 ConvRot experiment (2026-12-31)

We also successfully generated a native 6-step video on the same single V100 using the 228.04 GiB INT4 ConvRot quantization (separate experimental port; Q4 code is not yet in this patch set).

| 6-step, same test prompt / seed | QTIP2 Max | INT4 ConvRot |
|---|---:|---:|
| End-to-end | **6m31s** | **12m25s** |
| Warm step median | 42.9 s | 101.9 s |
| Expert layers resident | 35/36 | 18/36 |
| Warm-step SSD read | 3.258 GiB | 109.27 GiB |

The maintainer found the INT4 sample visually clearer, but it took 1.91× as long and generated different motion/framing. This is one subjective sample comparison rather than a general quality guarantee.

[Full Q4 benchmark](docs/INT4-CONVROT-BENCHMARK.md) · [Q4 MP4](examples/V100-INT4-ConvRot-DMD2-6step.mp4) · [Q2/Q4 frames](examples/QTIP2-vs-INT4-6step.jpg)

![QTIP2 versus INT4 ConvRot](examples/QTIP2-vs-INT4-6step.jpg)

中文：同种子同六步，Q4 实测 12 分 25 秒，Q2 实测 6 分 31 秒。项目维护者主观认为该 Q4 样片更清晰；Q4 每热步读取约 109.27 GiB SSD，画面和动作亦有差异。此处仅发布基准和样片，Q4 适配代码尚未并入当前安装补丁。

### What changed

- SM70-friendly W4A8 compressed non-MoE dequantization and butterfly rotation.
- Exact QTIP2 expert unpack using tiled Triton; no approximation of expert selection. Slower fused alternatives were rejected.
- Native grouped-query attention with sinks and Volta FP16 Tensor Core tiles; mHC pre/post data-flow fusion.
- Compressed weight cache split across GPU and pinned/host RAM, with correct limited-cache fallback. Manual budgets and monitoring are explicit.
- Native ComfyUI model, text, latent, sampler, decoding and save nodes; optional Max/Original SM70 profiles and DMD2 adapter.

### Getting started

1. Read [INSTALL.md](install/INSTALL.md) and obtain the pinned upstream and SM70 Triton build. This is not an official Sand AI V100 release.
2. Apply the supplied patches in order in a fresh checkout; follow the documented dependency instructions. Keep your existing ComfyUI installation separate.
3. Obtain the QTIP2 model, encoder, VAEs and optional DMD2 LoRA **yourself from the linked publishers**, under their terms. No weights are bundled. Follow [workflow instructions](workflows/WORKFLOWS.md).
4. Import a Max or Standard 16-step / 6-step UI workflow. The benchmark harness is in [benchmark/](benchmark/). Do not publish an unauthenticated ComfyUI endpoint.

### Memory budget and safety

| Preset | Expert cache | Observed behavior |
|---|---|---|
| 103 GiB host + 22 GiB GPU (native Max) | 35/36 layers, 6 GPU + 29 RAM | Complete 6/16-step runs; ~3.258 GiB SSD read per warmed step |
| 107 GiB host + 22 GiB GPU (experimental CLI) | 36/36 layers, 6 GPU + 30 RAM | Warmed 3-step test: zero process physical SSD reads; native 6-step trial crossed a conservative swap-growth guard, so not the default |

Cache budgets are not total device memory. Target hardware: 32 GiB SM70 V100, approximately 121 GiB usable system RAM, PCIe Gen3 ×16. Keep at least 8 GiB system RAM and 1 GiB VRAM available; watch actual memory/IO and lower the cache if your machine is smaller. One job at a time. The tested 103/22 preset peaked near 29.7 GiB total GPU usage and ~109 GiB process RAM with at least ~12.5 GiB available RAM.

### 中文说明

这是面向单卡 V100 32GB 的 **MAGI-2 社区非官方实验移植及优化补丁**。原生 ComfyUI 可直接导入 6步 DMD2 和 16步标准工作流。完整 16 步从约20分36秒降低到13分22秒，六步实际成片约6分31秒。原算子与优化算子可切换，保留完整专家和注意力计算，但不同浮点运算顺序可能改变细节，不声称无损。

103GiB内存+22GiB显存的实测安全配置驻留35/36层专家；107/22的实验CLI曾实现36/36层、热步零SSD物理读，但 UI+LoRA 的一次运行触发保守交换空间阈值，所以默认不拉满。仓库不包含任何模型/LoRA权重，仅复现补丁、脚本、工作流与原创测试视频。请阅读原许可证：**非商业用途、禁止未授权商用及训练其它AI模型**，不是传统开源许可证。

### Upstream credits

- [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2), original model and license.
- [alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/ea49edfa58da4d28a40ccc1c521d02b368c81856), pinned source base.
- [Peuqui/triton SM7x](https://github.com/Peuqui/triton/tree/2adbae8bc220233f2c68234c577dacf3baf60890), community Volta Triton support (MIT license; no third-party wheel distributed here).
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI), native workflow host.

This release is experimental research software, provided as-is; inspect quality and resource use on your own system. No endorsement or production-readiness guarantees.