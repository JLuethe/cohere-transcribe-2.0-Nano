#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source_dir="$project/.runtime/crispasr-source"
build_dir="$project/.runtime/hexagon-build"
ggml_revision=1c9bc9943061adb75142f0b1385f779c76379539
image=ghcr.io/snapdragon-toolchain/arm64-linux@sha256:f21ad1fbdc7bd00db4dc9b8f07b92a8c49fb920e18b7d5697ee4914e58daf392

if [[ ! -f $source_dir/ggml/src/ggml-hexagon/CMakeLists.txt ||
    $(git -C "$source_dir/ggml" rev-parse HEAD) != "$ggml_revision" ]]; then
    printf 'Check out CrispASR and its pinned ggml submodule in %s. See README.md.\n' "$source_dir" >&2
    exit 1
fi

patch="$project/npu/release-hexagon-sessions.patch"
if ! git -C "$source_dir/ggml" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$source_dir/ggml" apply "$patch"
fi

mkdir -p -- "$build_dir"
podman run --rm --platform linux/amd64 --userns=keep-id --network=none \
    --volume "$source_dir:/workspace/crispasr-source:ro" \
    --volume "$build_dir:/workspace/hexagon-build" \
    --entrypoint /bin/bash "$image" -ec '
        cmake -S /workspace/crispasr-source/ggml -B /workspace/hexagon-build -G Ninja \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
            -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
            -DCMAKE_C_COMPILER_TARGET=aarch64-linux-gnu -DCMAKE_CXX_COMPILER_TARGET=aarch64-linux-gnu \
            -DPREBUILT_LIB_DIR=linux_aarch64 \
            -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_HEXAGON=ON -DGGML_CPU=OFF \
            -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF \
            -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT"
        cmake --build /workspace/hexagon-build --parallel 10 --target ggml-hexagon htp-v81
    '
