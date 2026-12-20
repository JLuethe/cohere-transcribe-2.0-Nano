# Comparing the Nano audio frontends

The [archived HexEngine frontend](https://github.com/abdelkareemkobo/hexengine/blob/9dca766acda3afd99dcd06c29fa661b865df8f44/runtime/cohere2.c) and CrispASR 0.8.57 both produced 100 valid frames from 16,001 samples on the A16. HexEngine retained a final all-zero masked frame. CrispASR dropped it. The [four comparisons](mel-results.json) gave the following maximum absolute differences over the 128 normalized features per valid frame.

| Input | Largest absolute error |
|---|---:|
| Silence | 0 |
| Impulse at the first sample | 0.00000191 |
| 440 Hz sine at 16 kHz | 0.00000191 |
| Stereo sine at 48 kHz | 0.00000328 |

Both used the same GGUF filter bank and window. The stereo test fed the archived WAV reader three repeated samples per frame with different left and right amplitudes. The reference averaged both channels and each group of three in float64 before calling CrispASR. This checks the entire frontend, not arbitrary sample rates or speech recognition.

## Reproduction

Use the existing A16 setup, the pinned HexEngine archive and a Python environment with NumPy and gguf. The build script extracts only the archived runtime and license into the ignored runtime folder. It builds a standalone CLI plus a separate frontend harness. The archived full recognizer expects a Safetensors model and cannot consume the existing Q8_0 GGUF directly.

```sh
bash comparison/build.sh /path/to/hexengine
LD_LIBRARY_PATH="$PWD/.runtime/crispasr-zenbook-a16" OPENBLAS_NUM_THREADS=1 python comparison/fixtures.py
```

## Existing public clip logs

[The historical CPU and NPU results](agreement.json) cover the same English and Arabic recordings. Each CPU file contains four identical outputs. The single selected NPU output matched CPU in both languages. Word and character disagreement was zero both raw and after NFC normalization, Unicode case folding, punctuation replacement and whitespace collapse. Numbers are left as written. Character comparisons include spaces. CPU output is a comparison baseline, so this cannot measure recognition accuracy against a human transcript.

`python comparison/transcripts.py` reads local article-audio logs. The real-time factor divides the rounded transcription time by audio duration. Model startup is excluded. These historical runs used unequal sample counts and different settings and cannot establish a paired speedup.

## Stereo conversion

After the frontend fixture run, use Python with NumPy to run resample.py. It inserts a sample dump into a temporary copy of the archived frontend before pre-emphasis. A float64 control averages the two channels and uses linear interpolation for upsampling or means of integer-bounded boxes for downsampling. All four sample counts matched. [Maximum absolute error](resample.json) was zero at 8 and 16 kHz and below 2e-8 at 44.1 and 48 kHz. This tests the specified arithmetic, including asymmetric channel values and odd lengths. It does not evaluate alias rejection.
