#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    printf 'Usage: %s [audio.wav [language]]\n' "$0"
    exit 0
fi
if (( $# > 2 )); then
    printf 'Usage: %s [audio.wav [language]]\n' "$0" >&2
    exit 2
fi

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime="$project/.runtime"
model="$runtime/downloads/cohere-transcribe-2-nano-q8_0.gguf"
if [[ ! -d $runtime/crispasr || ! -s $model ]]; then
    printf '%s\n' 'Run ./setup.sh to install CrispASR and the Nano weights.' >&2
    exit 1
fi

binary="$runtime/crispasr-zenbook-a16/crispasr"
repack=1
if [[ ! -x $binary || ${CRISPASR_GGUF_REPACK:-1} == 0 ]]; then
    binary=$(find "$runtime/crispasr" -type f -name crispasr -perm -u=x -print -quit)
    repack=0
fi
if [[ -z $binary ]]; then
    printf '%s\n' 'The CrispASR executable is missing from .runtime/crispasr.' >&2
    exit 1
fi

audio=${1:-$runtime/sample.wav}
language=${2:-auto}
if (( $# == 0 )); then language=en; fi
if [[ ! -f $audio || ! -r $audio ]]; then
    printf 'Cannot read audio file %s\n' "$audio" >&2
    exit 1
fi

# Enable repacking by default only with the tested Zenbook CPU library.
export CRISPASR_GGUF_REPACK="${CRISPASR_GGUF_REPACK:-$repack}"
exec "$binary" --no-gpu --no-timestamps -t "${NANO_THREADS:-12}" -m "$model" -f "$audio" -l "$language"
