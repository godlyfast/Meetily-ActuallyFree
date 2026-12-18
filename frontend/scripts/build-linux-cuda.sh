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
#   build-linux-cuda.sh install <prefix>  copy the built app to <prefix>/bin and <prefix>/lib
#
# Environment: CUDA_PATH (default /opt/cuda), CMAKE_CUDA_ARCHITECTURES (default 89, RTX 40 series),
# CARGO_BUILD_JOBS and CMAKE_BUILD_PARALLEL_LEVEL (default 8).
#
# ONNX Runtime (speech, VAD and speaker models) is loaded at run time so the speaker model can use
# CUDA: the app and the tests need libonnxruntime.so.1 1.22 or newer with the CUDA provider, from
# a package such as Arch's onnxruntime-cuda or from ORT_DYLIB_PATH. Without CUDA the models run
# on that runtime's CPU provider. MEETILY_ONNX_STATIC=1 links upstream's CPU-only runtime instead.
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
    nice -n 10 cargo test --locked -p meetily --release --no-default-features --features "$features" --lib "$@"
    ;;
  install)
    prefix="${1:?usage: $0 install <prefix>}"
    # Tauri looks for resources in ../lib/<productName> relative to the executable.
    product="$(sed -n 's/^ *"productName": *"\(.*\)",*$/\1/p' "$ROOT/frontend/src-tauri/tauri.conf.json" | head -1)"
    [[ -n "$product" && -x "$release/meetily" ]] || { echo "Build the app first." >&2; exit 1; }
    install -d "$prefix/bin" "$prefix/lib/$product"
    install -m 755 "$release/meetily" "$release/llama-helper" "$release/meetily-ffmpeg" "$prefix/bin/"
    rm -rf "${prefix:?}/lib/$product/templates" "${prefix:?}/lib/$product/resources"
    cp -r "$release/templates" "$release/resources" "$prefix/lib/$product/"
    echo "Installed to $prefix (data directory: $prefix/bin/data)"
    if [[ "${MEETILY_ONNX_STATIC:-}" != 1 && ! -e "$prefix/bin/libonnxruntime.so.1" ]] \
      && ! ldconfig -p | grep 'libonnxruntime\.so\.1 ' >/dev/null; then
      echo "Warning: no libonnxruntime.so.1 next to the app or on the system. This build cannot" >&2
      echo "record without one: install it, or set ORT_DYLIB_PATH in the launcher." >&2
    fi
    ;;
  *)
    sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    exit 2
    ;;
esac
