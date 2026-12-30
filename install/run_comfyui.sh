#!/usr/bin/env bash
# Launch isolated V100 ComfyUI; default loopback only, no remote service setup.
set -euo pipefail
target=''
profile=optimized
port=8188
device="${CUDA_VISIBLE_DEVICES:-0}"
usage(){ echo "Usage: $0 --target DIR [--profile original|optimized] [--port 8188] [--gpu 0]"; }
while (($#)); do
  case "$1" in
    --target) target="${2:?missing target}"; shift 2;;
    --profile) profile="${2:?missing profile}"; shift 2;;
    --port) port="${2:?missing port}"; shift 2;;
    --gpu) device="${2:?missing gpu}"; shift 2;;
    -h|--help) usage; exit 0;;
    *) usage >&2; exit 2;;
  esac
done
[[ -n "$target" && ( "$profile" == original || "$profile" == optimized ) ]] || { usage >&2; exit 2; }
[[ "$port" =~ ^[0-9]+$ ]] && ((port >= 1024 && port <= 65535)) || { echo 'Invalid port.' >&2; exit 2; }
[[ "$device" =~ ^[0-9]+$ ]] || { echo 'Select one physical GPU by index.' >&2; exit 2; }
target="$(cd -- "$target" && pwd -P)"
py="$target/.venv/bin/python"
[[ -x "$py" && -f "$target/ComfyUI/main.py" && -d "$target/triton_overlay" ]] || {
  echo 'Installation incomplete.' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$device"
export PYTHONPATH="$target/triton_overlay"
export TRITON_CACHE_DIR="$target/triton_cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 TORCH_COMPILE_DISABLE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-12}"
export MAGI2_SM70_TRITON=1 MAGI2_SM70_FINITE_GUARD=1
export MAGI2_CACHE_ALL_NONMOE=1 MAGI2_HOST_RESERVE_GIB="${MAGI2_HOST_RESERVE_GIB:-10}"
# Disable unvalidated experimental tuning knobs and old overrides.
unset MAGI2_SM70_GEMM_GU MAGI2_SM70_GEMM_DN MAGI2_SM70_GEMM_BM MAGI2_SM70_TRITON_STAGE1
if [[ "$profile" == optimized ]]; then
  lib="$target/native/libmagi_w4a8_sm70.so"
  [[ -f "$lib" ]] || { echo 'Missing locally compiled W4 library.' >&2; exit 1; }
  if [[ -f "$target/native/cuda-toolkit-root.txt" ]]; then
    IFS= read -r cuda_root < "$target/native/cuda-toolkit-root.txt"
    if [[ -d "$cuda_root/lib64" ]]; then export LD_LIBRARY_PATH="$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
  fi
  export MAGI2_CACHE_NONMOE_VRAM=1 MAGI2_CACHE_NONMOE_PARTIAL=1
  export MAGI2_SM70_W4_MODE=butterfly MAGI2_SM70_W4_LIB="$lib" MAGI2_SM70_W4_STRICT=0
  export MAGI2_SM70_QTIP2_OPT=1 MAGI2_SM70_QTIP2_BLOCK=256 MAGI2_SM70_QTIP2_WARPS=4 MAGI2_SM70_QTIP2_PAIR=1 MAGI2_SM70_QTIP2_INTERLEAVE=1
  export MAGI2_SM70_ATTN=triton MAGI2_SM70_ATTN_BM=64 MAGI2_SM70_ATTN_BN=64 MAGI2_SM70_ATTN_WARPS=4 MAGI2_SM70_ATTN_STAGES=1
  export MAGI2_SM70_MHC=1
else
  export MAGI2_CACHE_NONMOE_VRAM=0 MAGI2_CACHE_NONMOE_PARTIAL=0
  export MAGI2_SM70_W4_MODE=off MAGI2_SM70_QTIP2_OPT=0 MAGI2_SM70_ATTN=off MAGI2_SM70_MHC=0
fi
"$py" - <<'PY'
import torch, importlib.metadata as m
assert torch.__version__ == "2.9.1+cu126", torch.__version__
assert m.version("triton") == "3.6.0+sm7x.2adbae8bc2"
assert torch.cuda.is_available(), "No CUDA device visible"
assert torch.cuda.get_device_capability(0) == (7,0), "This port is specifically for SM70"
print("GPU:", torch.cuda.get_device_name(0))
PY
frontend="$("$py" - <<'PY'
import importlib.metadata as m
p=m.distribution("comfyui-frontend-package").locate_file("comfyui_frontend_package/static")
print(p)
PY
)"
[[ -d "$frontend" ]] || { echo "ComfyUI frontend missing: $frontend" >&2; exit 1; }
echo "Starting $profile profile on http://127.0.0.1:$port (stop with Ctrl-C)"
cd -- "$target/ComfyUI"
exec "$py" main.py --disable-dynamic-vram --disable-async-offload --disable-xformers --offline   --disable-auto-launch --preview-method none --listen 127.0.0.1 --port "$port"   --front-end-root "$frontend" --disable-all-custom-nodes --whitelist-custom-nodes MAGI-2-ComfyUI
