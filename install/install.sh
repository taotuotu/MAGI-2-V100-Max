#!/usr/bin/env bash
# Install into an isolated Linux x86-64 directory. No model weights downloaded.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
release="$(cd -- "$here/.." && pwd -P)"
comfy_commit='6e8488ef986067631e9c86e2a14360644b105663'
magi_commit='ea49edfa58da4d28a40ccc1c521d02b368c81856'
wheel_name='triton-3.6.0+sm7x.2adbae8bc2-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl'
wheel_sha='7b11b73c51d9cd8c7f494c001785ab0c1d78edb0db994dbfb82224b86d909bf1'
wheel_url='https://github.com/Peuqui/triton/releases/download/v3.6.0-sm7x.2adbae8bc2/triton-3.6.0%2Bsm7x.2adbae8bc2-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl'
target=''
python_bin="${PYTHON_BIN:-python3.12}"
local_wheel=''
nvcc_bin="${NVCC:-nvcc}"
mode=check
usage(){ cat <<EOF
Usage:
  $0 --target /path/to/new-directory --check [--python python3.12]
  $0 --target /path/to/new-directory --install [--python python3.12] [--wheel file.whl] [--nvcc nvcc]
--check performs offline prerequisite checks. --install downloads pinned source
repositories and dependencies, verifies Triton wheel, applies patches, builds
a local SM70 shared library. Neither mode downloads model weights.
EOF
}
while (($#)); do
  case "$1" in
    --target) target="${2:?missing target}"; shift 2;;
    --python) python_bin="${2:?missing python}"; shift 2;;
    --wheel) local_wheel="${2:?missing wheel file}"; shift 2;;
    --nvcc) nvcc_bin="${2:?missing nvcc executable}"; shift 2;;
    --check) mode=check; shift;;
    --install) mode=install; shift;;
    -h|--help) usage; exit 0;;
    *) usage >&2; exit 2;;
  esac
done
[[ -n "$target" ]] || { usage >&2; exit 2; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
  echo 'Linux x86-64 is required by the verified Triton wheel.' >&2; exit 1; }
for command in "$python_bin" "$nvcc_bin" git curl sha256sum tar stat; do
  command -v "$command" >/dev/null || { echo "Missing command: $command" >&2; exit 1; }
done
"$python_bin" - <<'PY'
import sys
assert sys.version_info[:2] == (3,12), "Use Python 3.12 (tested: 3.12.16)"
import venv
print("Python", sys.version.split()[0])
PY
"$nvcc_bin" --version
"$nvcc_bin" --version | grep -q 'release 12\.' || { echo 'Use CUDA toolkit 12.x, not CUDA 13 (removed SM70 codegen).' >&2; exit 1; }
for f in "$release/patches/0001-sm70-v100-port.patch" "$release/patches/0002-max-v100.patch" "$release/patches/kernels/sm70_w4a8_fused.cu" "$here/requirements-v100.txt"; do
  [[ -s "$f" ]] || { echo "Missing release file: $f" >&2; exit 1; }
done
if [[ -n "$local_wheel" ]]; then
  [[ -f "$local_wheel" && "$(stat -c %s "$local_wheel")" == 186262223 ]] || { echo "Unexpected wheel size." >&2; exit 1; }
  printf '%s  %s\n' "$wheel_sha" "$local_wheel" | sha256sum -c -
fi
if [[ -e "$target" ]]; then
  [[ -d "$target" && -z "$(find "$target" -mindepth 1 -maxdepth 1 -print -quit)" ]] || {
    echo "Refusing nonempty target. Use a new directory." >&2; exit 1; }
fi
echo "ComfyUI $comfy_commit (v0.45.2); MAGI-2-ComfyUI $magi_commit"
echo "Torch 2.9.1+cu126; verified SM70 Triton 3.6.0+sm7x.2adbae8bc2 overlay."
[[ "$mode" == install ]] || { echo "Offline prerequisite checks passed. Nothing installed."; exit 0; }
mkdir -p -- "$target"
target="$(cd -- "$target" && pwd -P)"
mkdir -p -- "$target/wheels" "$target/native"
clone_pin(){
  local url="$1" sha="$2" dest="$3"
  git init -q "$dest"
  git -C "$dest" remote add origin "$url"
  git -C "$dest" fetch --depth 1 origin "$sha"
  git -C "$dest" checkout --detach FETCH_HEAD
  [[ "$(git -C "$dest" rev-parse HEAD)" == "$sha" ]]
}
clone_pin https://github.com/Comfy-Org/ComfyUI.git "$comfy_commit" "$target/ComfyUI"
node="$target/ComfyUI/custom_nodes/MAGI-2-ComfyUI"
clone_pin https://github.com/alisson-anjos/MAGI-2-ComfyUI.git "$magi_commit" "$node"
bash "$here/apply_patches.sh" --repo "$node" --patch-dir "$release/patches" --apply
"$python_bin" -m venv "$target/.venv"
py="$target/.venv/bin/python"
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu126   'torch==2.9.1+cu126' 'torchvision==0.24.1+cu126'
# Do not load both upstream unmodified requirements files into one solver run:
# ComfyUI pins comfy-kitchen==0.2.41 while MAGI-2 needs >=0.2.42.
# The verified override is comfy-kitchen==0.2.45.
printf '%s\n' 'torch==2.9.1+cu126' 'torchvision==0.24.1+cu126' > "$target/torch-constraints.txt"
"$py" -m pip install -c "$target/torch-constraints.txt" -r "$here/requirements-v100.txt"
"$py" -m pip check
wheel="$target/wheels/$wheel_name"
if [[ -n "$local_wheel" ]]; then cp -- "$local_wheel" "$wheel"
else curl -fL --retry 3 --connect-timeout 30 "$wheel_url" -o "$wheel"; fi
[[ "$(stat -c %s "$wheel")" == 186262223 ]]
printf '%s  %s\n' "$wheel_sha" "$wheel" | sha256sum -c -
"$py" -m pip install --no-deps --target "$target/triton_overlay" "$wheel"
# Build from source; no opaque .so or cubin is distributed.
ccbin=()
if [[ -n "${MAGI2_NVCC_HOST_CXX:-}" ]]; then ccbin=(-ccbin "$MAGI2_NVCC_HOST_CXX")
elif command -v g++-13 >/dev/null; then ccbin=(-ccbin "$(command -v g++-13)"); fi
"$nvcc_bin" -O3 --fmad=false -arch=sm_70 --shared -Xcompiler -fPIC --cudart shared   "${ccbin[@]}" "$release/patches/kernels/sm70_w4a8_fused.cu" -o "$target/native/libmagi_w4a8_sm70.so"
# Remember only local installation metadata, never credentials.
nvcc_real="$(readlink -f -- "$(command -v "$nvcc_bin")")"
cuda_root="$(dirname -- "$(dirname -- "$nvcc_real")")"
printf '%s\n' "$cuda_root" > "$target/native/cuda-toolkit-root.txt"
PYTHONPATH="$target/triton_overlay" "$py" - <<'PY'
import sys, importlib.metadata as m, torch
assert torch.__version__ == "2.9.1+cu126", torch.__version__
assert torch.version.cuda == "12.6"
assert m.version("triton") == "3.6.0+sm7x.2adbae8bc2"
if torch.cuda.is_available():
    assert "sm_70" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
    print("CUDA archs", torch.cuda.get_arch_list())
print("PASS pinned Python/Torch/Triton runtime; no video inference run")
PY
echo "Installed into $target. Place authorized weights manually; see INSTALL.md."
echo "Run: bash $here/run_comfyui.sh --target '$target'"
