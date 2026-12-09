#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )) || [[ -n ${1:-} && $1 != --cpu-only ]]; then
    printf 'Usage: %s [--cpu-only]\n' "$0" >&2
    exit 2
fi
if [[ ${1:-} != --cpu-only ]]; then
    for device in /dev/fastrpc-cdsp /dev/dma_heap/system; do
        if [[ ! -c $device ]]; then
            printf 'The device %s is missing from this session. Check it from the Zenbook desktop terminal.\n' "$device" >&2
            exit 1
        fi
        if [[ ! -r $device || ! -w $device ]]; then
            printf 'Read and write access is required for %s. See the temporary device ACL in README.md.\n' "$device" >&2
            exit 1
        fi
    done
fi

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime="$project/.runtime"
model="$runtime/downloads/cohere-transcribe-2-nano-q8_0.gguf"
lab=${NANO_HEXAGON_ROOT:-"$HOME/local-ai/qwen4-cpu/accel-research"}
package="$lab/linux-arm64-snapdragon/llama-b12973"
lib="$package/lib"
fastrpc="$lab/fastrpc-src/src/.libs"
firmware="$lab/asus-firmware/QualcommBSP/NPU/qcnspmcdm8480/CDSP"

if [[ ! -s $model ]]; then
    printf '%s\n' 'Run ./setup.sh to install the Nano weights.' >&2
    exit 1
fi
for file in "$package/include/gguf.h" "$lib/libggml-htp-v81.so" \
    "$fastrpc/libcdsprpc.so" "$firmware/fastrpc_shell_unsigned_3"; do
    if [[ ! -r $file ]]; then
        printf 'Missing Qwen4 accelerator asset %s\n' "$file" >&2
        exit 1
    fi
done

build=$(mktemp -d "$runtime/npu-probe.XXXXXX")
trap 'rm -rf -- "$build"' EXIT
export LD_LIBRARY_PATH="$fastrpc:$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ADSP_LIBRARY_PATH="$lib;$firmware${ADSP_LIBRARY_PATH:+;$ADSP_LIBRARY_PATH}"
c++ -std=c++17 -O2 -Wall -Wextra -I"$package/include" "$project/npu/projection.cpp" \
    -L"$lib" -Wl,-rpath-link,"$lib" -lggml-hexagon -lggml-cpu -lggml -lggml-base -o "$build/projection"
"$build/projection" "$model" "$@"
