Pithos is a dependency-free C engine that runs Liquid AI's LFM2.5-24B-A2B, LFM2.5-8B-A1B, LFM3-1.7B,
LFM3-Audio-2B, LFM3-Omni-2B, d1-2B and d1-Omni-2B, LFM2.5-Embedding-350M, and Qwen3.6-35B-A3B,
Qwen4-35B-A3B and Inkling 2 Mini (experimental), locally, with a terminal chat, the Pandora web chat,
an OpenAI-compatible server and a terminal agent. This release reads the Qwen4 GGUFs of other
quantizers, such as AtomicChat's Uncensored files, and lets `build.sh` download the small dense
LFM2.5 models.

## Downloads

| File | For |
|---|---|
| `pithos-0.9.7-windows-x64.zip` | Windows 10 / 11, 64-bit (AVX2, AVX or scalar kernels chosen at run time) |
| `pithos-0.9.7-linux-x64.tar.gz` | Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04+, Debian 12+, RHEL / Rocky 9+, Fedora 35+...) |
| `pithos-0.9.7-linux-arm64.tar.gz` | Linux ARM64 (**experimental**): `pithos` for ARMv8.2 with dot product (Raspberry Pi 5, RK3566 / RK3588, Graviton 2+), `pithos-armv8` for older cores (Raspberry Pi 3 / 4) |
| `SHA256SUMS` | checksums of the archives |

The model is not included: download it as described in the README (LFM3-1.7B is 1.1 GB, the 8B
model 5.2 GB, the 24B model 14.5 GB, LFM3-Audio-2B 1.3 GB with its audio projector, LFM3-Omni-2B
2.0 GB and d1-Omni-2B 2.5 GB with their vision and audio projectors, d1-2B 1.5 GB with its vision
projector, Qwen3.6-35B-A3B 20.5 GB, Qwen4-35B-A3B 23.4 GB in two files (AtomicChat's
Uncensored one 23.1 GB), Inkling 2 Mini 11.7 GB, or
8.0 GB for its smallest file, LFM2.5-Embedding-350M 0.7 GB, or 0.4 GB as Q8_0), put it in a
`models` folder next to the program, then run for example `pithos --server --open` or
`pithos --agent`. On Linux, `bash build.sh --download-model=qwen4-35b-uncensored` (or
`lfm2.5-1.2b`, `lfm2.5-embedding`...) fetches and verifies a model.

The Windows binary is not signed, so SmartScreen may warn about an unknown publisher. The ARM64
binaries passed the kernel tests and a short generation on GitHub's ARM64 runners (Neoverse); they
have not been tried on single-board computers yet. Reports are welcome.

## What's new since v0.9.6

**Qwen4 files of other quantizers.** The GGUFs of
[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF),
a version of Qwen4-35B-A3B with its refusals removed (abliteration), stopped at loading or crashed:
they quantize the n-gram projections to Q6_K, where unsloth's files keep them in BF16. Pithos now
reads both, on the CPU and on Vulkan. With the `AD-IQ2_XXS` file (21.6 GiB in two files), on the
reference laptop:

| | Prompt | Generation |
|---|---:|---:|
| Vulkan (default here), `--bench 512,128`, warm | 57 tok/s | 17.4 tok/s |
| CPU only (`--gpu off`) | 21 tok/s | 6.0 tok/s |

Its perplexity on the head of the README in 512-token chunks is 4.1405 (Vulkan 4.1446) against
llama.cpp b12977's 4.0880. `bash build.sh --download-model=qwen4-35b-uncensored` downloads and
checks both files.

**The small dense LFM2.5 models in `build.sh`.** `--download-model=lfm2.5-230m` (or `lfm2.5-350m`,
`lfm2.5-1.2b`, `lfm2.5-1.2b-thinking`) fetches and verifies their Q4_K_M files (146, 219, 697 and
697 MiB). On the reference laptop they generate 152, 126, 40 and 36 tok/s on the CPU, and 320, 237,
127 and 125 tok/s with Vulkan.

The answers of every other model are the same as in v0.9.6. They were compared byte for byte on the
CPU and on Vulkan: LFM2.5-24B and 8B, LFM3-1.7B, LFM3-Audio-2B (transcription, spoken questions and
speech), LFM3-Omni-2B (pictures too), d1-2B and d1-Omni-2B (texts, recordings and videos),
LFM2.5-Embedding-350M, Qwen3.6, unsloth's Qwen4 and Inkling 2 Mini.

See the README for the full documentation and the measured results.
