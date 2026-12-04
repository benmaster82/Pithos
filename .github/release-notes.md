Pithos is a dependency-free C engine that runs Liquid AI's LFM2.5-24B-A2B, LFM2.5-8B-A1B, LFM3-1.7B,
LFM3-Audio-2B and d1-2B, and Qwen3.6-35B-A3B, Qwen4-35B-A3B and Inkling 2 Mini (experimental),
locally, with a terminal chat, the Pandora web chat, an OpenAI-compatible server and a terminal agent.
This release adds Qwen4-35B-A3B, released by Qwen the same day.

## Downloads

| File | For |
|---|---|
| `pithos-0.9.2-windows-x64.zip` | Windows 10 / 11, 64-bit (AVX2, AVX or scalar kernels chosen at run time) |
| `pithos-0.9.2-linux-x64.tar.gz` | Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04+, Debian 12+, RHEL / Rocky 9+, Fedora 35+...) |
| `pithos-0.9.2-linux-arm64.tar.gz` | Linux ARM64 (**experimental**): `pithos` for ARMv8.2 with dot product (Raspberry Pi 5, RK3566 / RK3588, Graviton 2+), `pithos-armv8` for older cores (Raspberry Pi 3 / 4) |
| `SHA256SUMS` | checksums of the archives |

The model is not included: download it as described in the README (LFM3-1.7B is 1.1 GB, the 8B
model 5.2 GB, the 24B model 14.5 GB, LFM3-Audio-2B 1.3 GB with its audio projector, d1-2B 1.5 GB
with its vision projector, Qwen3.6-35B-A3B 20.5 GB, Qwen4-35B-A3B 23.4 GB in two files, Inkling 2
Mini 11.7 GB, or 8.0 GB for its smallest file), put it in a `models` folder next to the program,
then run for example `pithos --server --open` or `pithos --agent`.

The Windows binary is not signed, so SmartScreen may warn about an unknown publisher. The ARM64
binaries passed the kernel tests and a short generation on GitHub's ARM64 runners (Neoverse); they
have not been tried on single-board computers yet. Reports are welcome.

## What's new since v0.9.1

**Qwen4-35B-A3B (experimental).** Qwen's new model keeps the layer stack of Qwen3.6 (Gated
DeltaNet and attention layers, 256 experts, 8 of them and a shared one per token) and adds three
things, all implemented in Pithos:

- **hyper-connections**: four residual streams instead of one, mixed by small low-rank networks
  before every block and at the output, in place of the layer norms;
- **n-gram embeddings**: on one layer, the bigram and trigram ending at each token pick 16 rows of a
  table of 160 million rows (11 GB, the second file of the model). Only those rows are read, so the
  table stays on disk;
- **sparse attention**: past 2,048 tokens of context, each attention layer reads only the 512 blocks
  of 4 positions its indexer scores best, plus the token's own incomplete block.

The file is unsloth's `UD-IQ2_XXS` (two files, 23.4 GB): keep them in the same folder and pass the
first one with `-m`. With Vulkan every layer runs on the GPU and the routed experts on the CPU; the
most used experts also live in the VRAM that is left (about 750 of them on a 4 GB GPU). Past 2,048
tokens each attention layer stops for the CPU to choose the blocks its tokens read.

| Qwen4-35B-A3B UD-IQ2_XXS on a 6-core laptop with 16 GB of RAM and a 4 GB laptop GPU, warm | Prompt | Generation |
|---|---:|---:|
| CPU only (`--gpu off`) | 12.0 tok/s | 6.0 tok/s |
| **Vulkan (default)** | **52.3 tok/s** | **18.3 tok/s** |

Checked against llama.cpp b12977: the same token ids, and perplexity 1.2347 on the CPU and 1.2330 on
Vulkan against 1.2368 on the license text in 512-token chunks; 3.1678 against 3.1568 on the README
in chunks of 2,304 tokens, where the sparse attention works past 2,048 (3.1753 with dense
attention). The chat template (reasoning effort, tool turns) and tool calls work in the terminal
chat, the server, Pandora and the agents.

**Other changes.**
- Models split in several GGUF files (`-00001-of-00002.gguf` ...) open from their first file.
- `--ppl` keeps the logits of one batch at a time, not of a whole chunk: long chunks with a large
  vocabulary no longer need gigabytes of RAM. The results do not change.

The other models give the same answers and perplexities as in v0.9.1.

See the README for the full documentation and the measured results.
