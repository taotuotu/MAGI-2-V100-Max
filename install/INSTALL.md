# Reproduce the MAGI-2 V100 port

**Community / experimental port. Not an official Sand AI, NVIDIA or ComfyUI release.** Intended for personal, non-commercial use on NVIDIA Volta SM70. The upstream MAGI Model Community License applies to the modified MAGI-2 code and derivative weights; see the repository LICENSE, NOTICE and MODIFICATIONS. Other upstream dependencies and companion models retain their own licenses. The release does not include model weights, wheel binaries, compiled libraries, user data, or credentials.

## Tested environment

| Component | Tested value |
|---|---|
| GPU | NVIDIA Volta SM70, V100-class 32 GiB |
| Host RAM | approximately 121 GiB (the high-cache tests used a machine with nominal 128 GB) |
| OS | Linux x86-64 |
| Driver | NVIDIA 580.196.07 |
| Python | 3.12.16 |
| PyTorch | 2.9.1+cu126, CUDA runtime 12.6 |
| TorchVision | 0.24.1+cu126 |
| Local CUDA compiler | CUDA Toolkit 12.4.131 (`nvcc`); use CUDA 12.x, not CUDA 13 |
| ComfyUI | v0.45.2, commit `6e8488ef986067631e9c86e2a14360644b105663` |
| ComfyUI frontend | 1.58.5 |
| MAGI-2-ComfyUI | upstream commit `ea49edfa58da4d28a40ccc1c521d02b368c81856` |
| Triton in Torch environment | 3.5.1 (not used for SM70 inference) |
| Triton overlay | 3.6.0+sm7x.2adbae8bc2 (see below) |
| Triton bundled ptxas | 12.8.93 |

The PyTorch wheel includes the SM70 target. V100 has native FP16 Tensor Cores, not the modern BF16, FP8 or INT8 Tensor Core modes. This port separately uses FP16 execution where appropriate and retains FP32-sensitive operations. The original quantized QTIP2 weights remain unchanged. Do not install a generic newer CUDA/Triton package and assume it supports Volta.

The required Python packages are listed in [requirements-v100.txt](requirements-v100.txt). One deliberate compatibility override is `comfy-kitchen==0.2.45`: the ComfyUI base requirements pin 0.2.41, but MAGI-2-ComfyUI requires at least 0.2.42. Do not install both unmodified requirements files into the same environment. The isolated test system skipped some unrelated optional ComfyUI nodes and workflow media packages; a fresh pip resolver may install the workflow media dependencies automatically. The MAGI-2 nodes do not require all ordinary ComfyUI optional nodes.

### SM70 Triton source and verification

- Maintainer branch: [Peuqui/triton: sm7x-tensor-cores](https://github.com/Peuqui/triton/tree/sm7x-tensor-cores)
- Commit: `2adbae8bc220233f2c68234c577dacf3baf60890`
- Maintainer release: [v3.6.0-sm7x.2adbae8bc2](https://github.com/Peuqui/triton/releases/tag/v3.6.0-sm7x.2adbae8bc2)
- Wheel: `triton-3.6.0+sm7x.2adbae8bc2-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`
- Expected size: 186262223 bytes
- SHA-256: `7b11b73c51d9cd8c7f494c001785ab0c1d78edb0db994dbfb82224b86d909bf1`

This is a third-party community build, not the stock Triton release. The release metadata and downloaded bytes were compared against the stated SHA-256. A checksum establishes byte identity, not a security endorsement. The install script fetches this exact wheel from the maintainer's GitHub release, verifies size and digest, and installs it with `--no-deps --target <target>/triton_overlay`. The launcher sets `PYTHONPATH` to that overlay without replacing PyTorch's normal Triton dependency. Do not use this overlay for unrelated models or torch.compile/Inductor without separate testing.

## 1. Prepare prerequisites

Use a **new isolated directory**, not an existing production ComfyUI checkout. Required tools: Git, curl, GNU coreutils, tar, Python 3.12 with venv, a compatible CUDA 12.x toolkit including `nvcc`, a CUDA-compatible C++ compiler and the NVIDIA driver. For example, on a Debian/Ubuntu system with Python 3.12 available:

```bash
sudo apt install git curl build-essential python3.12 python3.12-venv ffmpeg
```

Install CUDA Toolkit 12.x according to NVIDIA's instructions for your distribution. The runtime package from PyTorch is CUDA 12.6 while the actual locally compiled custom kernel used Toolkit 12.4.131; a driver and compiler compatible with those components are required. CUDA 13 drops compilation for SM70. On new distributions use a CUDA-compatible host compiler such as GCC/G++ 13; do not downgrade the system compiler. Set `MAGI2_NVCC_HOST_CXX=/usr/bin/g++-13` if needed.

The CUDA shared library is built locally from the included `patches/kernels/sm70_w4a8_fused.cu` using `nvcc -O3 --fmad=false -arch=sm_70 --shared -Xcompiler -fPIC --cudart shared`. No precompiled kernel binary is supplied. The driver and CUDA toolkit are not installed or modified by these scripts.

## 2. Install software only

Run these commands from the release repository root. The check mode is offline and makes no changes.

```bash
bash install/install.sh --target "$HOME/magi2-v100" --check
bash install/install.sh --target "$HOME/magi2-v100" --install
```

If your CUDA Toolkit is not on PATH, pass `--nvcc /usr/local/cuda-12.4/bin/nvcc`. If you already downloaded the exact community wheel from the maintainer, add `--wheel /path/to/triton-...whl`; the size and digest will still be checked. A failed setup does not remove other files; use a new empty target to retry, or diagnose the isolated incomplete directory.

The script fetches pinned ComfyUI and MAGI-2-ComfyUI commits from the upstream GitHub repositories, applies both patch sets in order, installs the pinned dependencies and builds a local SM70 CUDA library. It creates no external service, modifies no system Python or existing ComfyUI installation, and **does not download model weights**.

To apply only the source patches in your own clean pinned MAGI-2-ComfyUI checkout:

```bash
git clone https://github.com/alisson-anjos/MAGI-2-ComfyUI.git /path/to/new-magi2
git -C /path/to/new-magi2 checkout --detach ea49edfa58da4d28a40ccc1c521d02b368c81856
bash install/apply_patches.sh --repo /path/to/new-magi2 --check
bash install/apply_patches.sh --repo /path/to/new-magi2 --apply
```

The patch order is `0001-sm70-v100-port.patch`, then `0002-max-v100.patch`. The check script applies both in an independent archived tree, and refuses an unexpected upstream commit or a dirty checkout. It does not apply patches to stock ComfyUI itself.

## 3. Obtain authorized weights

Read the upstream license terms before downloading or using MAGI-2. Do not redistribute protected/non-commercial model weights under this project's source license. We used the QTIP TCQ 2-bit checkpoint from [Alissonerdx/MAGI-2-ComfyUI](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI), main payload pinned at `577887840a84a1471d778e1b2d31974982b75475` during the original tests. The main checkpoint has 38 weight shards (~127.84 GiB), plus the matching text encoder and audio/video components (~20.64 GiB). Allow roughly 150 GiB for model files, plus additional storage for environment, caches and outputs; keep at least 200 GiB free before starting a fresh install.

Follow the checkpoint distributor's instructions for the following standard layout. The source download script is not run automatically.

```text
<target>/ComfyUI/models/
  diffusion_models/
    qtip_2bit_sharded/
      model-00001-of-00038.safetensors ... model-00038-of-00038.safetensors
      model.safetensors.index.json
      audio_latent_stats.safetensors
      magi2.json
      LICENSE / NOTICE
  text_encoders/
    qwen3.5_27b_w4a8_int.safetensors
    Qwen3.5-27B/  (tokenizer/config files)
  vae/
    turbo_vae/  (config.json, model.safetensors, upstream license/notice)
    ear_vae/pretrained_weight/ear_vae_44k.pyt
    ear_vae/config/  (upstream EAR configs)
    Wan2.2_VAE.pth  (input-image VAE if required)
  loras/
    magi2_dmd2_v3_4-6step_WIP_g0042.safetensors  (optional)
```

Do not load arbitrary pickle-based checkpoint files from unknown parties. The required EAR VAE is from its upstream distributor, and the launcher sets `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1`. The optional LoRA used in this project is the corrected DMD2 v3 g0042 from the same Alissonerdx repository, 113280072 bytes, SHA-256 `585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091`. The six-step workflow is a **distilled alternative**, not identical in video quality to the 16-step baseline.

## 4. Run ComfyUI locally

```bash
bash install/run_comfyui.sh --target "$HOME/magi2-v100" --profile original --port 8188
# Stop the first process with Ctrl+C before launching a second:
bash install/run_comfyui.sh --target "$HOME/magi2-v100" --profile optimized --port 8188
```

The UI is intentionally bound to `127.0.0.1` only, not a public interface. Select one visible GPU with `--gpu 0` (replace the physical index if needed). Do not run large V100 inference services in parallel. Open `http://127.0.0.1:8188` in your browser and import the workflow JSONs in the release's `workflows/` folder. See their documentation for conservative and maximum-cache examples. The launcher disables unrelated custom nodes, dynamic VRAM management, async offload and xFormers, and activates offline mode.

Profiles:

- `original`: the earlier **SM70-compatible** Triton path, not unmodified upstream MAGI-2; useful as a reference or rollback. 
- `optimized`: activates the selected V100 paths below. This is not a claim of bitwise equivalence for the complete pipeline. QTIP2 decoding is checked for exact FP16 values; the W4 butterfly transform, GQA and mHC can introduce small floating-point order differences. Use the benchmark report for measured comparisons. Exact sampler mode excludes approximate residual-cache shortcuts; it does not mean every kernel is bitwise identical.

```bash
# Common to both profiles:
MAGI2_SM70_TRITON=1
MAGI2_SM70_FINITE_GUARD=1
MAGI2_CACHE_ALL_NONMOE=1
MAGI2_HOST_RESERVE_GIB=10
# Optimized profile:
MAGI2_CACHE_NONMOE_VRAM=1
MAGI2_CACHE_NONMOE_PARTIAL=1
MAGI2_SM70_W4_MODE=butterfly
MAGI2_SM70_W4_LIB=<target>/native/libmagi_w4a8_sm70.so
MAGI2_SM70_W4_STRICT=0
MAGI2_SM70_QTIP2_OPT=1
MAGI2_SM70_QTIP2_BLOCK=256
MAGI2_SM70_QTIP2_WARPS=4
MAGI2_SM70_QTIP2_PAIR=1
MAGI2_SM70_QTIP2_INTERLEAVE=1
MAGI2_SM70_ATTN=triton
MAGI2_SM70_ATTN_BM=64
MAGI2_SM70_ATTN_BN=64
MAGI2_SM70_ATTN_WARPS=4
MAGI2_SM70_ATTN_STAGES=1
MAGI2_SM70_MHC=1
```

These flags are set by the launcher, not pasted into a shell verbatim. The native-library fallback is enabled by default; inspect logs to verify the fast path actually activates. Do not force the high-cache workflow on a smaller card or host. On a 32 GiB V100 and ~121 GiB usable system RAM, the validated high-cache example used 107 GiB RAM cache plus 22 GiB GPU cache, subject to actual free RAM/VRAM and the temporary memory requirements of each resolution. For initial validation start at 640x352, ~5 seconds, 12.5 fps, and a conservative budget, then measure before increasing resolution or cache. A 16 GiB V100 or smaller-RAM system requires different tuning and was not fully validated here.

## 5. Verify or roll back

- Check dependencies: `<target>/.venv/bin/python -m pip check`.
- Verify the overlay (not the bare virtualenv):

```bash
PYTHONPATH="$HOME/magi2-v100/triton_overlay" "$HOME/magi2-v100/.venv/bin/python" -c 'import torch, importlib.metadata as m; print(torch.__version__, torch.version.cuda, m.version("triton")); print(torch.cuda.get_device_capability(0), torch.cuda.get_arch_list())'
```

- Confirm the Web UI registers the MAGI-2 nodes and recognizes the selected checkpoint, then run a small real 16-step test and optional six-step LoRA test. Verify the video and audio streams and review actual generated output.
- For quality/pacing reference, use the same seed, prompt, dimensions, duration, frame rate, model and sampler while comparing original and optimized **16-step** runs. Six-step DMD2 changes the sampler workload and cannot be treated as solely a kernel optimization.
- If a candidate fails, stop that instance and restart with `--profile original`; the weights are shared and do not need to be redownloaded. Restore or create a clean isolated checkout if necessary. No unrelated production service should be stopped automatically.

### Reproducibility scope

The original hardware generated actual videos with audio using the versions above. The release's sequential patch application and Bash syntax checks were independently run on an isolated checkout. A full clean internet dependency installation on another Linux machine has not been repeated by this contributor; package availability, driver/compiler configuration and available VRAM/RAM can vary. The provided script is an independently reproducible installation path, not a guarantee across all V100 configurations.
