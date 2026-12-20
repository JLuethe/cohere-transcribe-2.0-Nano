#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .runtime/hex-archive
git -C "${1:?HexEngine checkout}" archive 9dca766acda3afd99dcd06c29fa661b865df8f44 runtime LICENSE |tar -xC .runtime/hex-archive
for file in .runtime/hex-archive/runtime/cohere2.c comparison/frontend.c; do
    gcc -O2 -march=armv8.6-a+dotprod+i8mm+fp16+bf16+lse+rcpc -pthread -I.runtime/hex-archive/runtime \
        -o ".runtime/hex-archive/$(basename "$file" .c)" "$file" -lm -ldl -licui18n -licuuc
done
