Pithos is a dependency-free C engine that runs Liquid AI's LFM2.5-24B-A2B, LFM2.5-8B-A1B, LFM3-1.7B,
LFM3-Audio-2B, LFM3-Omni-2B, d1-2B and d1-Omni-2B, and Qwen3.6-35B-A3B, Qwen4-35B-A3B and Inkling 2
Mini (experimental), locally, with a terminal chat, the Pandora web chat, an OpenAI-compatible server
and a terminal agent. This release adds LFM2.5-Embedding-350M, which turns texts into vectors for
search, and fixes the small dense LFM2.5 models (230M, 350M, 1.2B).

## Downloads

| File | For |
|---|---|
| `pithos-0.9.6-windows-x64.zip` | Windows 10 / 11, 64-bit (AVX2, AVX or scalar kernels chosen at run time) |
| `pithos-0.9.6-linux-x64.tar.gz` | Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04+, Debian 12+, RHEL / Rocky 9+, Fedora 35+...) |
| `pithos-0.9.6-linux-arm64.tar.gz` | Linux ARM64 (**experimental**): `pithos` for ARMv8.2 with dot product (Raspberry Pi 5, RK3566 / RK3588, Graviton 2+), `pithos-armv8` for older cores (Raspberry Pi 3 / 4) |
| `SHA256SUMS` | checksums of the archives |

The model is not included: download it as described in the README (LFM3-1.7B is 1.1 GB, the 8B
model 5.2 GB, the 24B model 14.5 GB, LFM3-Audio-2B 1.3 GB with its audio projector, LFM3-Omni-2B
2.0 GB and d1-Omni-2B 2.5 GB with their vision and audio projectors, d1-2B 1.5 GB with its vision
projector, Qwen3.6-35B-A3B 20.5 GB, Qwen4-35B-A3B 23.4 GB in two files, Inkling 2 Mini 11.7 GB, or
8.0 GB for its smallest file, LFM2.5-Embedding-350M 0.7 GB, or 0.4 GB as Q8_0), put it in a
`models` folder next to the program, then run for example `pithos --server --open` or
`pithos --agent`. On Linux, `bash build.sh --download-model=lfm2.5-embedding` (or
`lfm2.5-embedding-q8`) fetches and verifies a model.

The Windows binary is not signed, so SmartScreen may warn about an unknown publisher. The ARM64
binaries passed the kernel tests and a short generation on GitHub's ARM64 runners (Neoverse); they
have not been tried on single-board computers yet. Reports are welcome.

## What's new since v0.9.5

**LFM2.5-Embedding-350M: vectors for search.** Liquid AI's
[LFM2.5-Embedding-350M](https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M) does not write: it
turns a text into 1,024 numbers. Texts with close meanings get close vectors, which is what semantic
search and RAG need: find the passages that answer a question, then hand them to a chat model. It
reads 11 languages, Italian, Spanish, German, French and Japanese among them, and a question in one
language finds a passage in another.

- `pithos -m LFM2.5-Embedding-350M-F16.gguf --embed "query: ..."` prints a text's vector as a JSON
  array.
- With `--server`, OpenAI's `POST /v1/embeddings`: `input` a string or an array of strings,
  `encoding_format` `float` or `base64`. Code written for OpenAI's Python client works by changing
  the address.
- Start a text with `query: ` or `document: `, as the model card says. A text longer than 512
  tokens is cut there, as sentence-transformers cuts it.
- The vectors have length 1, as llama.cpp's and OpenAI's, so the dot product is the cosine.

With the F16 file, the vectors are Liquid's own: checked against sentence-transformers on 12 texts
(English, Italian and Japanese queries and passages, special characters, an empty text, one of
1,083 tokens), the tokens are the same and the cosine is 1.000000. The Q8_0 file is half the size
and moves the vectors by less than 0.001 in cosine, with the same rankings. On the reference
laptop's CPU, a query takes 0.05 s and a passage of 434 tokens 2.2-2.4 s (F16) or 1.7-2.0 s
(Q8_0). The model runs on the CPU only.

sentence-transformers gives other vectors for the shorter texts of a batch: it pads them, and the
padding reaches their vectors through the model's convolution (0.517 instead of 0.499 in the
README's example). Pithos encodes each text alone, which is what sentence-transformers gives with
`batch_size=1`. An index built in batches with sentence-transformers and queried with Pithos still
works, but close scores may swap.

**The small dense LFM2.5 models work** (contributed by @GameGC in #6). LFM2.5-230M, 350M and
1.2B-Instruct now answer: on v0.9.5, 230M gave nothing and 350M stray words. They use their
template's own generation prompt, and 1.2B-Thinking opens its reasoning by itself, as before. Raw
prompts (`--raw`, `/v1/completions`) now start with the BOS token when the model's GGUF asks for
it, so LFM2.5 models continue the text instead of looping. The bidirectional LFM2.5-Encoder models
and LFM2.5-ColBERT are refused with a message.

The chat answers of the other models are the same as in v0.9.5. They were compared byte for byte on
the CPU and on Vulkan: LFM2.5-24B (Vulkan only) and 8B, LFM3-1.7B, LFM3-Audio (transcription and
speech), LFM3-Omni-2B, d1-2B, d1-Omni-2B, Qwen3.6, Qwen4, and both Inkling 2 Mini files. LFM3-1.7B
and LFM2.5-8B were also compared on Direct3D 12 and OpenCL. Only the raw completions of the LFM2.5
models changed, with the BOS token.

See the README for the full documentation and the measured results.
