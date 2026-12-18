#!/usr/bin/env bash
# Local Linux build with CUDA for Whisper (whisper.cpp) and the summary sidecar (llama.cpp).
#
# build-linux.sh makes the portable cpu and vulkan release bundles. This script instead builds an
# unbundled binary against the CUDA toolkit installed on this machine, with native CPU flags. The
# result needs the same CUDA libraries at run time, so it is for the machine it was built on.
#
#   build-linux-cuda.sh helper            build the llama-helper sidecar
#   build-linux-cuda.sh app               build target/release/meetily (run `helper` first)
#   build-linux-cuda.sh test <args>...    cargo test for the app crate with the same features
#   build-linux-cuda.sh runtime           fetch the ONNX Runtime the app ships with (see below)
#   build-linux-cuda.sh install <prefix>  copy the built app, and that runtime, to <prefix>/bin and
#                                         <prefix>/lib (close the installed app first)
#
# Environment: CUDA_PATH (default /opt/cuda), CMAKE_CUDA_ARCHITECTURES (default 89, RTX 40 series),
# CARGO_BUILD_JOBS and CMAKE_BUILD_PARALLEL_LEVEL (default 8).
#
# ONNX Runtime (speech, VAD and speaker models) is loaded at run time so the speaker model can use
# CUDA. `runtime` downloads the tested onnxruntime-gpu 1.32.0 wheel from PyPI, checks it and its
# three libraries against pinned SHA-256 hashes, and keeps the libraries in
# frontend/src-tauri/binaries/onnxruntime-linux. `install` copies them next to the app, where it
# looks first; `test` uses them unless ORT_DYLIB_PATH is set. They use the system's CUDA 13 and
# cuDNN 9; without those the models run on the runtime's CPU provider.
# MEETILY_ONNX_STATIC=1 links upstream's CPU-only runtime instead and needs none of this.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export CUDA_PATH="${CUDA_PATH:-/opt/cuda}"
export PATH="$CUDA_PATH/bin:$PATH"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
export CMAKE_POSITION_INDEPENDENT_CODE=ON
export TAURI_GPU_FEATURE=cuda

# Toolchain workarounds. Each can go once the dependency named is updated.
# CMake 4 refuses the minimum versions declared by the vendored whisper.cpp and llama.cpp.
export CMAKE_POLICY_VERSION_MINIMUM="${CMAKE_POLICY_VERSION_MINIMUM:-3.5}"
# whisper.cpp 1.7.1 (whisper-rs-sys 0.11.1) targets compute_52, which CUDA 13 removed, and
# CUDA 13's CUB headers need C++17.
export CMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-89}"
export CMAKE_CUDA_STANDARD=17
export CMAKE_CUDA_FLAGS="-DCCCL_IGNORE_DEPRECATED_CPP_DIALECT"
# whisper-rs-sys 0.11.1 fails to generate bindings with clang 23; use the ones it ships.
export WHISPER_DONT_GENERATE_BINDINGS=1
# Cargo 1.100 nests build-script output one level deeper. tauri-build 2.6.3 still derives the
# target directory as OUT_DIR/../../.. and then collides with another package's build directory.
export __CARGO_TEMPORARY_BUILD_DIR_NEW_LAYOUT_OPT_OUT=1

OSTYPE="${OSTYPE:-linux-gnu}" source "$ROOT/frontend/scripts/linux-cuda-env.sh"

triple="$(rustc -vV | sed -n 's/^host: //p')"
features="cuda"
[[ "${MEETILY_ONNX_STATIC:-}" == 1 ]] || features="$features,onnx-cuda"
release="$ROOT/target/release"

# The ONNX Runtime the CUDA build was measured with (see the header).
ort_version=1.32.0
ort_wheel_url=https://files.pythonhosted.org/packages/36/c2/0b73c15631ede13dcb3a29767f47793888bb513085dca90e9b4bcda5a846/onnxruntime_gpu-1.32.0-cp311-cp311-manylinux_2_28_x86_64.whl
ort_wheel_sha256=04d62a0c3df806ece84aa0021b5a5fa7f0ec4a677e96703fb6d7b64c49f12580
ort_dir="$ROOT/frontend/src-tauri/binaries/onnxruntime-linux"
declare -A ort_files=(
  [libonnxruntime.so.1.32.0]=61fa9201253ff6365ffc7a32e3f2a7ff1b26eefa39c57f0896b39c41b87f9b10
  [libonnxruntime_providers_shared.so]=8ef51f6bf2c621fc129f625b22241fa6f9a5870bc08eaf2fdd279169ec40d09a
  [libonnxruntime_providers_cuda.so]=3a713469f37396ead280b85510b6df284a0ba332abc66a7a98d75a0fba989aa4
)
runtime_ready() {
  local file
  for file in "${!ort_files[@]}"; do
    echo "${ort_files[$file]}  $ort_dir/$file" | sha256sum --check --status - 2>/dev/null || return 1
  done
}

cmd="${1:-}"
shift || true

case "$cmd" in
  helper)
    cd "$ROOT"
    # llama.cpp in llama-cpp-sys-2 0.1.146 uses cuda::make_strided_iterator without including
    # its header, which CUDA 13.5 no longer pulls in indirectly.
    export CMAKE_CUDA_FLAGS="$CMAKE_CUDA_FLAGS -include cuda/iterator"
    CMAKE_DISABLE_FIND_PACKAGE_OpenSSL=TRUE nice -n 10 \
      cargo build --locked -p llama-helper --no-default-features --release --features cuda
    mkdir -p frontend/src-tauri/binaries
    install -m 755 "$release/llama-helper" "frontend/src-tauri/binaries/llama-helper-$triple"
    ;;
  app)
    cd "$ROOT/frontend"
    [[ -x "src-tauri/binaries/llama-helper-$triple" ]] || { echo "Run '$0 helper' first." >&2; exit 1; }
    nice -n 10 corepack pnpm exec tauri build --no-bundle --features "custom-protocol,$features" \
      -- --locked --no-default-features
    ;;
  test)
    cd "$ROOT"
    if [[ -z "${ORT_DYLIB_PATH:-}" && ",$features," == *,onnx-cuda,* ]] && runtime_ready; then
      export ORT_DYLIB_PATH="$ort_dir/libonnxruntime.so.$ort_version"
    fi
    nice -n 10 cargo test --locked -p meetily --release --no-default-features --features "$features" --lib "$@"
    ;;
  runtime)
    if ! runtime_ready; then
      mkdir -p "$ort_dir"
      wheel="$ort_dir/onnxruntime-gpu.whl.part"
      curl -fL --retry 3 --progress-bar -o "$wheel" "$ort_wheel_url"
      echo "$ort_wheel_sha256  $wheel" | sha256sum --check --quiet - || { rm -f "$wheel"; exit 1; }
      members=()
      for file in "${!ort_files[@]}"; do members+=("onnxruntime/capi/$file"); done
      unzip -o -j -q "$wheel" "${members[@]}" -d "$ort_dir"
      rm -f "$wheel"
      runtime_ready || { echo "The extracted ONNX Runtime does not match its pinned hashes." >&2; exit 1; }
    fi
    echo "ONNX Runtime $ort_version ready in $ort_dir"
    ;;
  install)
    prefix="$(realpath -m "${1:?usage: $0 install <prefix>}")"
    # Tauri looks for resources in ../lib/<productName> relative to the executable.
    product="$(sed -n 's/^ *"productName": *"\(.*\)",*$/\1/p' "$ROOT/frontend/src-tauri/tauri.conf.json" | head -1)"
    [[ -n "$product" && -x "$release/meetily" ]] || { echo "Build the app first." >&2; exit 1; }
    if pgrep -f "^$prefix/bin/meetily( |$)" >/dev/null; then
      echo "The app in $prefix is running; close it first." >&2; exit 1
    fi
    # A build that loads ONNX Runtime at run time (feature onnx-cuda) gets the pinned runtime.
    bundle_runtime=0
    if grep -qa ORT_DYLIB_PATH "$release/meetily"; then
      runtime_ready || { echo "This build needs the pinned ONNX Runtime: run '$0 runtime' first." >&2; exit 1; }
      bundle_runtime=1
    fi
    install -d "$prefix/bin" "$prefix/lib/$product"
    install -m 755 "$release/meetily" "$release/llama-helper" "$release/meetily-ffmpeg" "$prefix/bin/"
    if (( bundle_runtime )); then
      for file in "${!ort_files[@]}"; do install -m 755 "$ort_dir/$file" "$prefix/bin/"; done
      ln -sfn "libonnxruntime.so.$ort_version" "$prefix/bin/libonnxruntime.so.1"
    fi
    rm -rf "${prefix:?}/lib/$product/templates" "${prefix:?}/lib/$product/resources"
    cp -r "$release/templates" "$release/resources" "$prefix/lib/$product/"
    echo "Installed to $prefix (data directory: $prefix/bin/data)"
    ;;
  *)
    sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    exit 2
    ;;
esac
