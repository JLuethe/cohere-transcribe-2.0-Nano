# Cohere Transcribe 2 Nano with CrispASR

CrispASR v0.8.57 runs the 450M-parameter Nano model offline using Q8_0 GGUF weights. This project provides a CPU setup for ARM64 Linux and a Hexagon v81 NPU setup tested on the ASUS Zenbook A16.

Setup needs `curl`, `tar`, `sha256sum`, `flock`, and `ffmpeg`. It downloads about 535 MB into `.runtime/` and checks the files against their published SHA-256 hashes.

## Run a sample

```bash
./setup.sh && ./transcribe.sh
```

This transcribes the English FLEURS clip from Cohere’s model card. After setup, transcription uses local files and works offline. [CrispASR ARM64 release](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.57) · [Nano Q8_0 weights](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF/blob/main/cohere-transcribe-2-nano-q8_0.gguf) · [Cohere model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)

## Transcribe your own audio

```bash
ffmpeg -i recording.m4a -ar 16000 -ac 1 -c:a pcm_s16le recording.wav
./transcribe.sh recording.wav en
```

Omit the language for automatic detection. The script defaults to 12 CPU threads. To time a run on the Zenbook A16’s 12 higher-clocked cores, use `time taskset -c 6-17 ./transcribe.sh`. This measures the full CLI run, including model loading. Set `NANO_THREADS` to try a different thread count.

On the Zenbook A16 (UX3607OA), setup prepares a separate runtime using CrispASR’s Armv8.2 CPU library. Its Q8_0 repacking matched the compatibility path’s text on the test recording and ran faster. Set `CRISPASR_GGUF_REPACK=0` to use the compatibility path.

## Hexagon NPU projection probe

From the Zenbook desktop terminal, run `taskset -c 6-17 ./npu/probe.sh`. The probe uses the libraries, DSP firmware files, and FastRPC setup from the Qwen4 accelerator experiment. Set `NANO_HEXAGON_ROOT` if that setup lives outside `~/local-ai/qwen4-cpu/accel-research`. [Qwen4 accelerator bring-up](https://github.com/JLuethe/S16-Qwen4-35B-A3B/blob/master/accelerators/BRINGUP.md)

If the devices exist and the probe reports a permissions error, grant your login temporary access and retry:

```bash
sudo setfacl -m "u:$(id -un):rw" /dev/fastrpc-cdsp /dev/dma_heap/system &&
  taskset -c 6-17 ./npu/probe.sh
```

The probe reads a real Nano encoder weight matrix from the downloaded Q8_0 model. It runs one projection over 128 synthetic frames on each backend and requires both HTP0 output arrays to match the CPU within 2.5% relative L2 error. It times the operation with input and output transfers. Use `--cpu-only` to verify the CPU reference in a session without access to `/dev/fastrpc-cdsp` and `/dev/dma_heap/system`.

The Zenbook desktop run passed on Hexagon v81. The CPU reference took 1,000.9 µs and `HTP0` took 223.5 µs, including input and output transfers. Relative L2 error was 1.177% and 1.182% on the two synthetic inputs. The CPU reference used the ggml libraries bundled with the Qwen4 Hexagon runtime.

## Transcribe on Hexagon v81

The CPU release and the Hexagon module must use the same ggml revision. To build the module for this CrispASR release, fetch its source and submodules into `.runtime/`:

```bash
src=.runtime/crispasr-source
git init "$src" &&
  git -C "$src" fetch --depth=1 https://github.com/CrispStrobe/CrispASR.git \
    4706da34367afc6f3ca5ed2b628e812cb98aaa9f &&
  git -C "$src" checkout --detach FETCH_HEAD &&
  git -C "$src" submodule update --init --recursive
```

Run `./npu/build-hexagon.sh` once. It cross-compiles the matching ARM64 plugin and Hexagon v81 DSP library with the Snapdragon toolchain image in rootless Podman. The x86-64 toolchain image runs through QEMU on the Zenbook. The first build can take several minutes. The script patches the backend to release its DSP sessions before unloading FastRPC.

```bash
taskset -c 6-13 ./npu/transcribe.sh recording.wav en
```

With no arguments, the command transcribes the bundled English sample. It defaults to eight CPU threads for the operations that fall back to CPU and checks that CrispASR selected `HTP0` before returning a transcript. CPU transcription remains available through `./transcribe.sh`.

On the Zenbook, warm inference with eight threads on cores 6–13 took 118 ms on HTP0 and 233 ms on CPU for the article’s 10.56-second English demo audio. For the 10.02-second Arabic demo audio, it took 189 ms on HTP0 and 222 ms on CPU. The medians use six runs per mode after warmup, with both demo MP3s decoded to 16 kHz WAV. CPU and HTP0 produced identical text on both clips and the bundled 29.3-second sample. [Article and demo audio](https://kareemai.com/blog/snapdragon-x2-cohere-transcribe-2-lossless.html)

## License

The scripts, patch and notes in this repository are released under the [MIT License](LICENSE). The patch modifies the ggml Hexagon backend used by CrispASR, which is MIT licensed. The Cohere Transcribe model weights and the sample audio downloaded by the setup script are not included and keep their own licenses.
