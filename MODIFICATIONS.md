# Modifications to upstream MAGI-2-ComfyUI

This is an **unofficial, non-commercial V100/Volta adaptation** of MAGI-2
and the MAGI-2-ComfyUI integration. It is not affiliated with or endorsed
by Sand AI or the upstream ComfyUI node maintainer. The patch material and
its MAGI-based functionality are distributed subject to the accompanying
MAGI Model Community License Agreement and NOTICE. Do not construe this
repository as a commercial authorization or an unrestricted open-source
license. See the upstream agreement, including sections III, IV, V.2 and
Annex 1, and obtain separate written commercial authorization when required.

Upstream source for the patches:
[alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI),
commit [ea49edfa58da4d28a40ccc1c521d02b368c81856](https://github.com/alisson-anjos/MAGI-2-ComfyUI/commit/ea49edfa58da4d28a40ccc1c521d02b368c81856),
dated 2026-12-30T09:26:47Z. It is an integration of
[SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2). All upstream
copyright notices, LICENSE, NOTICE, and backend/native/licenses are
retained by applying the patches to the upstream checkout.

## Patch sequence and modified files

Apply in the following order to an unmodified pinned checkout.

### 1. `patches/0001-sm70-v100-port.patch`

Base single-GPU SM70 compatibility and original grouped fast path. This
patch changes six upstream files; no model weights are changed.

| File | Modifications |
|---|---|
| `__init__.py` | Initially configures FP16-reduction and TF32 flags for the Volta device. Patch 2 removes the import-time CUDA initialization again; pipeline retains the needed precision settings. |
| `backend/attention.py` | Legacy SM70 capability guard, FP32-sensitive handling and supported PyTorch/SDPA fallbacks rather than unsupported BF16/FlashAttention paths. |
| `backend/native/transformer.py` | Device-aware FP16 compute selection for Volta, FP32 SwiGLU/normalization-sensitive arithmetic, attention fallback and native pre-adapter dtype compatibility. |
| `backend/pipeline.py` | Defines Volta-compatible SDPA function, selects supported text/latent/decoder dtype paths, converts CPU BF16 conditioning before GPU transfer, and retains FP32 sensitive math. |
| `backend/qwen_w4a8.py` | Volta-compatible text encoder and W4A8/FP32 fallback, with software treatment of unsupported low-precision paths. |
| `backend/w4a8_ops.py` | SM70 capability/dtype checks, software E4M3FN scales, exact QTIP2 trellis unpack fallback and grouped Triton path, W4A8 unpack/FP32 rotation fallback, supported GQA handling, safer low-memory non-MoE cache and prefetch, device/precision guarded grouped MoE execution and checked fallback. |

### 2. `patches/0002-max-v100.patch`

Optional optimized kernels, cache layout, and integration into the native UI.
Ten files are touched, five of which are new.

| File | Modifications |
|---|---|
| `__init__.py` | Removes the import-time CUDA flag initialization added by Patch 1, restoring upstream file content. |
| `backend/attention.py` | Dispatches supported SM70 inputs to an opt-in native GQA implementation, preserving fallback when unsuitable. |
| `backend/attention_sm70_gqa.py` **(new)** | Capability/shape-gated native GQA modes with learned softmax sink, FP32 online statistics, supported Torch LSE alternatives and pinned Triton compiler check. Original implementation based on the model attention semantics and public framework interfaces. |
| `backend/attention_sm70_triton.py` **(new)** | SM70 tiled attention with direct strided Q/K/V addressing, no K/V materialization or padded D136 computation; exact full-context/non-causal semantics and learned zero-value sink. |
| `backend/pipeline.py` | Moves the Volta full-precision reduction and TF32 flags into the device-aware pipeline setup, and distinguishes sampler checkpoint/profile identity. |
| `backend/sm70_mhc.py` **(new)** | Optional Triton FP32 four-stream hyperconnection pre/post mixing, avoiding redundant temporary tensors. |
| `backend/sm70_qtip2_opt.py` **(new)** | Optional software FP8-scale decode and efficient flat byte tiles for exact QTIP TCQ2 expert unpack. Existing quantization, routing and numerical representation retained. |
| `backend/sm70_w4a8_fused.py` **(new)** | Guarded ctypes wrapper for locally compiled native CUDA kernels; original FP32 rotation mode and optional integer butterfly mode, current-stream asynchronous execution, controlled fallback and strict testing. |
| `backend/w4a8_ops.py` | Optional native W4A8, QTIP2 and mHC dispatch; SM70 grouped-GEMM fast-path controls; split RAM/VRAM expert residency and non-MoE cache allocation; fixed native LoRA BF16-on-Volta adapters/compute dtype and memory headroom. |
| `nodes.py` | Adds native sampler's Max/Standard profile selector and transactional restore of environment overrides, differentiating checkpoint identity and preserving original workflow use. |

### Companion CUDA source

`patches/kernels/sm70_w4a8_fused.cu` **(new)** is an original CUDA C
implementation for canonical MAGI-2 non-MoE W4A8: nibble decode,
E4M3FN software scale conversion, round/clamp and channel scale, with an
optional radix-4 integer inverse-hadamard butterfly. Build it locally
against CUDA 12.x targeting SM70; no precompiled binary is included.
The kernel is not intended to be bitwise identical to the original floating
rotation in butterfly mode: the integer transform is exact until the
last channel scaling; operation order/rounding differs. Model and sampled
weight numerical tests characterize the difference.

The source is configured by the selected launcher environment. The UI
profile selector overrides candidate switches for Original (Standard), and
uses/restores the launcher's switches for Max. See installation instructions
for verified explicit switches.

## References and dependencies

- [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2) is the model and
  original inference source, under the MAGI Model Community License.
- [alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI)
  is the original ComfyUI integration, source base stated above.
- [Peuqui/triton SM7x Tensor Cores](https://github.com/Peuqui/triton/tree/sm7x-tensor-cores)
  and [upstream Triton discussion](https://github.com/triton-lang/triton/discussions/12517)
  describe the pinned Triton SM70 compiler used by these kernels. The
  compiler is a separate dependency, not redistributed in this patch
  package; the dependency retains its own license.
- [PyTorch SDPA implementation (v2.9.1)](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/transformers/cuda/attention.cu)
  is a reference for supported framework semantics and the optional
  LSE alternative, not a separately vendored implementation.
- [Atomic MAGI-2](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic)
  was evaluated as a different E8P/INT8 quantized inference approach.
  No Atomic weights or source are included here.

No additional external source tree, dependency wheel, copyrighted sample
asset, weight, LoRA checkpoint, server file backup, machine-specific path,
run log or credentials are distributed by these patches. The original
upstream media assets can remain in the recipient's checkout. Unchanged
upstream files are not duplicated in this package.

## Reproduction checks

The patches were generated from the actual deployed source differences,
with CRLF/LF normalized to LF. Both were independently checked against a
clean checkout of the pinned upstream commit using `git apply --check`,
then applied in sequence. For each stage, every modified/new text source
matched the corresponding tested source byte for byte after LF
normalization. All Python sources in the recreated checkout also passed
syntax compilation. Runtime, dependency installation, per-kernel GPU
accuracy, and final video-quality checks are separate; see the results
section of the repository.

| Artifact | SHA256 |
|---|---|
| `patches/0001-sm70-v100-port.patch` | `65d3a611349dfd3e51ca6580af3cee3b745b65f2d6fba4cda34423c18ccd5b33` |
| `patches/0002-max-v100.patch` | `fe3afda45d5cbc6dd7aff126f152e6ab83f8716b31b9f8edfd169b56b948d40e` |
| `patches/kernels/sm70_w4a8_fused.cu` | `15472b4cddd7a3dd1fdc4cf4792aa985ae10bf414fd1e590aba96d28fbdd23c6` |
