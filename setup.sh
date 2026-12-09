#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -sm) != 'Linux aarch64' ]]; then
    printf '%s\n' 'This setup requires Linux ARM64.' >&2
    exit 1
fi

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime="$project/.runtime"
downloads="$runtime/downloads"
mkdir -p -- "$downloads"
exec 9>"$runtime/setup.lock"
flock 9

staging=$(mktemp -d "$runtime/setup.XXXXXX")
trap 'rm -rf -- "$staging"' EXIT

fetch() {
    local name=$1 url=$2 checksum=$3
    local destination="$downloads/$name"

    if [[ -f $destination ]] && printf '%s  %s\n' "$checksum" "$destination" | sha256sum --check --status; then
        return
    fi

    printf 'Downloading %s\n' "$name" >&2
    curl --fail --location --silent --show-error --connect-timeout 15 --retry 2 \
        --output "$staging/$name" "$url"
    printf '%s  %s\n' "$checksum" "$staging/$name" | sha256sum --check --status || {
        printf 'Checksum mismatch for %s\n' "$name" >&2
        return 1
    }
    mv -fT -- "$staging/$name" "$destination"
}

archive=crispasr-linux-arm64.tar.gz
bundle="$runtime/crispasr"
if [[ ! -d $bundle ]]; then
    fetch "$archive" "https://github.com/CrispStrobe/CrispASR/releases/download/v0.8.57/$archive" \
        d4fd9a8e3dc8e3e7901ae8c456fe04681b4c2185f70285692902b7e22c31cb22
    mkdir -- "$staging/crispasr"
    tar -xzf "$downloads/$archive" -C "$staging/crispasr"
    binary=$(find "$staging/crispasr" -type f -name crispasr -perm -u=x -print -quit)
    if [[ -z $binary ]]; then
        printf '%s\n' 'The release archive did not contain an executable crispasr.' >&2
        exit 1
    fi
    "$binary" --version
    mv -T -- "$staging/crispasr" "$bundle"
fi

product=/sys/devices/virtual/dmi/id/product_name
zenbook_bundle="$runtime/crispasr-zenbook-a16"
if [[ -r $product && $(<"$product") == 'Zenbook A16 UX3607OA' && ! -d $zenbook_bundle ]]; then
    cpu_library=libggml-cpu-armv8.2_1.so
    cpu_library_path=$(find "$bundle" -type f -name "$cpu_library" -print -quit)
    if [[ -n $cpu_library_path ]]; then
        mkdir -- "$staging/zenbook-a16"
        for artifact in "$(dirname -- "$cpu_library_path")"/*; do
            if [[ ${artifact##*/} == libggml-cpu-* && ${artifact##*/} != "$cpu_library" ]]; then
                continue
            fi
            cp -al -- "$artifact" "$staging/zenbook-a16/"
        done
        mv -T -- "$staging/zenbook-a16" "$zenbook_bundle"
    fi
fi

model=cohere-transcribe-2-nano-q8_0.gguf
fetch "$model" "https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF/resolve/3288e3c84a0c6deb017035da4ff25406c2874f4e/$model" \
    190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037

if [[ ! -s $runtime/sample.wav ]]; then
    sample=fleurs_en_us_test_0346.wav
    fetch "$sample" "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/$sample" \
        260c4a80ab6b991f0c0c4b65ebdb5ddcd211a8f7c915bc2fe207c14b71073751
    ffmpeg -nostdin -hide_banner -loglevel error -i "$downloads/$sample" \
        -ar 16000 -ac 1 -c:a pcm_s16le "$staging/sample.wav"
    mv -T -- "$staging/sample.wav" "$runtime/sample.wav"
fi
