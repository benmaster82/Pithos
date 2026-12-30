Pithos is a dependency-free C engine that runs Liquid AI's LFM2.5-24B-A2B, LFM2.5-8B-A1B, LFM3-1.7B,
LFM3-Audio-2B, LFM3-Omni-2B, d1-2B and d1-Omni-2B, LFM2.5-Embedding-350M, and Qwen3.6-35B-A3B,
Qwen4-35B-A3B, Inkling 2 Mini and MiniCPM5-15B-A2.5B (experimental), locally, with a terminal chat,
the Pandora web chat, an OpenAI-compatible server and a terminal agent. This release adds
MiniCPM5-15B-A2.5B, with its prompts read on the GPU.

## Downloads

| File | For |
|---|---|
| `pithos-0.9.7.1-windows-x64.zip` | Windows 10 / 11, 64-bit (AVX2, AVX or scalar kernels chosen at run time) |
| `pithos-0.9.7.1-linux-x64.tar.gz` | Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04+, Debian 12+, RHEL / Rocky 9+, Fedora 35+...) |
| `pithos-0.9.7.1-linux-arm64.tar.gz` | Linux ARM64 (**experimental**): `pithos` for ARMv8.2 with dot product (Raspberry Pi 5, RK3566 / RK3588, Graviton 2+), `pithos-armv8` for older cores (Raspberry Pi 3 / 4) |
| `SHA256SUMS` | checksums of the archives |

The model is not included: download it as described in the README (LFM3-1.7B is 1.1 GB, the 8B
model 5.2 GB, the 24B model 14.5 GB, LFM3-Audio-2B 1.3 GB with its audio projector, LFM3-Omni-2B
2.0 GB and d1-Omni-2B 2.5 GB with their vision and audio projectors, d1-2B 1.5 GB with its vision
projector, Qwen3.6-35B-A3B 20.5 GB, Qwen4-35B-A3B 23.4 GB in two files (AtomicChat's
Uncensored one 23.1 GB), Inkling 2 Mini 11.7 GB, or
8.0 GB for its smallest file, MiniCPM5-15B-A2.5B 9.1 GB, LFM2.5-Embedding-350M 0.7 GB, or 0.4 GB as Q8_0), put it in a
`models` folder next to the program, then run for example `pithos --server --open` or
`pithos --agent`. On Linux, `bash build.sh --download-model=minicpm5-15b` (or
`qwen4-35b`, `lfm2.5-embedding`...) fetches and verifies a model.

The Windows binary is not signed, so SmartScreen may warn about an unknown publisher. The ARM64
binaries passed the kernel tests and a short generation on GitHub's ARM64 runners (Neoverse); they
have not been tried on single-board computers yet. Reports are welcome.

## What's new since v0.9.7

**MiniCPM5-15B-A2.5B (experimental).** [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)
is a mixture of experts built for agents on the device: 15 billion parameters, 160 experts of which
16 (plus a shared one) work on each token, about 2.5 billion active. It reasons before it answers
(`--reasoning off` turns that off) and calls tools in its own XML format, which the server turns into
OpenAI tool calls, so the web UI, the agent and opencode work with it. The Q4_K_M file (8.5 GiB) fits
in 16 GB of RAM: `bash build.sh --download-model=minicpm5-15b` downloads and checks it.

With Vulkan every layer runs on the GPU; while it generates, the most used experts live in VRAM and the
CPU computes the others. A prompt of 160 tokens or more runs all its experts on the GPU, layer by
layer: those not in VRAM go up from RAM through the GPU's copy engine while the GPU computes the layer
before. On the reference laptop (6-core CPU, 16 GB, 4 GB laptop GPU), `--bench 512,128`, warm:

| | Prompt | Generation |
|---|---:|---:|
| llama.cpp b12977, CPU only | 42.3 tok/s | 13.5 tok/s |
| Pithos, CPU only (`--gpu off`) | 37 tok/s | 14 tok/s |
| llama.cpp b12977, Vulkan (`-ngl 99 -ncmoe 20`, its best here) | 119.7 tok/s | 19.0 tok/s |
| **Pithos, Vulkan (default here)** | **145 tok/s** | **34 tok/s** |

The tokenizer gives the same ids as llama.cpp, the chat template the same text as the model's Jinja
template, the perplexity matches llama.cpp b12977 (5.8446 against 5.8319 on the head of the README),
and greedy answers are the same as llama.cpp's on the CPU and with Vulkan.

The answers of every other model are the same as in v0.9.7. They were compared byte for byte on the
CPU and on Vulkan: LFM2.5-24B and 8B, LFM3-1.7B, Qwen3.6, Qwen4 and Inkling 2 Mini.

See the README for the full documentation and the measured results.
