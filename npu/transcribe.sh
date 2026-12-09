#!/usr/bin/env bash
set -euo pipefail

if (( $# > 2 )) || [[ ${1:-} == --help ]]; then
    printf 'Usage: %s [audio.wav [language]]\n' "$0"
    if (( $# > 2 )); then exit 2; fi
    exit 0
fi

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime="$project/.runtime"
build="$runtime/hexagon-build"
plugin="$build/bin/libggml-hexagon.so"
dsp_dir="$build/src/ggml-hexagon"
model="$runtime/downloads/cohere-transcribe-2-nano-q8_0.gguf"
lab=${NANO_HEXAGON_ROOT:-"$HOME/local-ai/qwen4-cpu/accel-research"}
fastrpc="$lab/fastrpc-src/src/.libs"
firmware="$lab/asus-firmware/QualcommBSP/NPU/qcnspmcdm8480/CDSP"

binary="$runtime/crispasr-zenbook-a16/crispasr"
if [[ ! -x $binary && -d $runtime/crispasr ]]; then
    binary=$(find "$runtime/crispasr" -type f -name crispasr -perm -u=x -print -quit)
fi
if [[ ! -x $binary || ! -s $model ]]; then
    printf '%s\n' 'Run ./setup.sh to install CrispASR and the Nano weights.' >&2
    exit 1
fi
if [[ ! -s $plugin || ! -s $dsp_dir/libggml-htp-v81.so ]]; then
    printf '%s\n' 'Run ./npu/build-hexagon.sh to build the matching Hexagon libraries.' >&2
    exit 1
fi
for device in /dev/fastrpc-cdsp /dev/dma_heap/system; do
    if [[ ! -c $device || ! -r $device || ! -w $device ]]; then
        printf 'Cannot access %s. See the device permissions section in README.md.\n' "$device" >&2
        exit 1
    fi
done

audio=${1:-$runtime/sample.wav}
language=${2:-auto}
if (( $# == 0 )); then language=en; fi
if [[ ! -f $audio || ! -r $audio ]]; then
    printf 'Cannot read audio file %s\n' "$audio" >&2
    exit 1
fi

export GGML_BACKEND_PATH="$plugin"
export LD_LIBRARY_PATH="$fastrpc${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ADSP_LIBRARY_PATH="$dsp_dir;$firmware"
export CRISPASR_COHERE_V2_DIRECT_CONV="${CRISPASR_COHERE_V2_DIRECT_CONV:-1}"
export GGML_HEXAGON_OPPOLL="${GGML_HEXAGON_OPPOLL:-1}"

log=$(mktemp)
trap 'rm -f -- "$log"' EXIT
if ! transcript=$("$binary" --gpu-backend HTP0 --no-timestamps -t "${NANO_THREADS:-8}" \
    -m "$model" -f "$audio" -l "$language" 2>"$log"); then
    cat -- "$log" >&2
    exit 1
fi
cat -- "$log" >&2
if ! rg -q '^cohere_v2: encoder .*backend HTP0$' "$log"; then
    printf '%s\n' 'CrispASR did not select HTP0.' >&2
    exit 1
fi
printf '%s\n' "$transcript"
