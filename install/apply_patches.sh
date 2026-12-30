#!/usr/bin/env bash
# Apply the two reviewed MAGI-2 V100 patches to a clean pinned checkout.
set -euo pipefail
base='ea49edfa58da4d28a40ccc1c521d02b368c81856'
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
patch_dir="$here/../patches"
repo=''
mode=check
usage(){ echo "Usage: $0 --repo PATH [--patch-dir PATH] [--check|--apply]"; }
while (($#)); do
  case "$1" in
    --repo) repo="${2:?missing --repo path}"; shift 2;;
    --patch-dir) patch_dir="${2:?missing --patch-dir path}"; shift 2;;
    --check) mode=check; shift;;
    --apply) mode=apply; shift;;
    -h|--help) usage; exit 0;;
    *) usage >&2; exit 2;;
  esac
done
[[ -n "$repo" ]] || { usage >&2; exit 2; }
repo="$(cd -- "$repo" && pwd -P)"
patch_dir="$(cd -- "$patch_dir" && pwd -P)"
actual="$(git -C "$repo" rev-parse HEAD)"
[[ "$actual" == "$base" ]] || {
  echo "Expected MAGI-2-ComfyUI $base; found $actual. Use a fresh checkout." >&2; exit 1; }
[[ -z "$(git -C "$repo" status --porcelain --untracked-files=normal)" ]] || {
  echo "Checkout contains local changes or untracked files; refusing to touch it." >&2; exit 1; }
patches=("$patch_dir/0001-sm70-v100-port.patch" "$patch_dir/0002-max-v100.patch")
for p in "${patches[@]}"; do [[ -s "$p" ]] || { echo "Missing patch: $p" >&2; exit 1; }; done
# Preflight BOTH dependent patches against an archived clean source tree. This
# does not mutate the actual checkout or git worktree metadata.
stage="$(mktemp -d "${TMPDIR:-/tmp}/magi2-patchcheck.XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
git -C "$repo" archive --format=tar "$base" | tar -xf - -C "$stage"
git -C "$stage" init -q
for p in "${patches[@]}"; do
  git -C "$stage" apply --check --whitespace=nowarn "$p"
  git -C "$stage" apply --whitespace=nowarn "$p"
  echo "CHECK PASS $(basename -- "$p")"
done
[[ "$mode" == apply ]] || { echo "No changes made to $repo."; exit 0; }
for p in "${patches[@]}"; do git -C "$repo" apply --whitespace=nowarn "$p"; done
echo "Applied both patches to $repo (leave this checkout separate from production)."
