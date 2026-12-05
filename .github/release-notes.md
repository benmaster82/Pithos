Pithos is a dependency-free C engine that runs Liquid AI's LFM2.5-24B-A2B, LFM2.5-8B-A1B, LFM3-1.7B,
LFM3-Audio-2B and d1-2B, and Qwen3.6-35B-A3B, Qwen4-35B-A3B and Inkling 2 Mini (experimental),
locally, with a terminal chat, the Pandora web chat, an OpenAI-compatible server and a terminal agent.
This release reads prompts faster, most of all with Qwen4.

## Downloads

| File | For |
|---|---|
| `pithos-0.9.3-windows-x64.zip` | Windows 10 / 11, 64-bit (AVX2, AVX or scalar kernels chosen at run time) |
| `pithos-0.9.3-linux-x64.tar.gz` | Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04+, Debian 12+, RHEL / Rocky 9+, Fedora 35+...) |
| `pithos-0.9.3-linux-arm64.tar.gz` | Linux ARM64 (**experimental**): `pithos` for ARMv8.2 with dot product (Raspberry Pi 5, RK3566 / RK3588, Graviton 2+), `pithos-armv8` for older cores (Raspberry Pi 3 / 4) |
| `SHA256SUMS` | checksums of the archives |

The model is not included: download it as described in the README (LFM3-1.7B is 1.1 GB, the 8B
model 5.2 GB, the 24B model 14.5 GB, LFM3-Audio-2B 1.3 GB with its audio projector, d1-2B 1.5 GB
with its vision projector, Qwen3.6-35B-A3B 20.5 GB, Qwen4-35B-A3B 23.4 GB in two files, Inkling 2
Mini 11.7 GB, or 8.0 GB for its smallest file), put it in a `models` folder next to the program,
then run for example `pithos --server --open` or `pithos --agent`.

The Windows binary is not signed, so SmartScreen may warn about an unknown publisher. The ARM64
binaries passed the kernel tests and a short generation on GitHub's ARM64 runners (Neoverse); they
have not been tried on single-board computers yet. Reports are welcome.

## What's new since v0.9.2

**Every core on the prompt.** Besides the matrix products, a prompt batch has per-token work:
quantizing the activations, the attention's norms and rotation, the Gated DeltaNet convolution and,
in Qwen4, the hyper-connection mixers. That work ran on one thread while the other cores waited; it
now uses all of them. The results are the same, bit for bit, on every model.

**Qwen4's experts in VRAM, in the prompt too.** With Vulkan the most used experts live in the VRAM
left over, but a prompt batch sent all its experts to the CPU. Now the GPU computes the cached ones
while the CPU computes the others, as it already did while generating. The cache fills while the
model writes, so a chat's later prompts are the fastest.

Measured on a 6-core laptop with 16 GB of RAM and a 4 GB laptop GPU, `--bench 512,128`, alternating
v0.9.2 and v0.9.3, each run started with the GPU below 48 °C and the CPU cooled down:

| | v0.9.2 | v0.9.3 |
|---|---:|---:|
| Qwen4-35B-A3B, CPU only: prompt / generation | 13.8-14.9 / 7.0 tok/s | 28.7-28.8 / 7.6 tok/s |
| Qwen4-35B-A3B, Vulkan: prompt | 56-58 tok/s | 64.5-65.4 tok/s |
| Qwen4-35B-A3B, Vulkan: prompt after the generation | 47-48 tok/s | 67-68 tok/s |
| LFM2.5-8B-A1B, OpenCL: prompt | 284-293 tok/s | 306-315 tok/s |
| LFM2.5-24B-A2B, OpenCL: prompt | 131-146 tok/s | 136-163 tok/s |
| Qwen3.6-35B-A3B, CPU only: prompt / generation | 13.5-14.4 / 6.8-7.9 tok/s | 16-17 / 8.1-8.5 tok/s |
| d1-2B, CPU only: 9 questions over 421 tokens | 4.0 s | 3.7-3.8 s |
| LFM3-Audio-2B: speech, Vulkan / CPU only | 3.45x / 1.41x real time | 3.74x / 1.47x real time |

The other speeds are the same within the noise: LFM3-1.7B, Inkling 2 Mini, Qwen3.6's prompt with
Vulkan (90-102 tok/s in both when the disk cache holds the same experts) and the generation with a GPU. With Qwen4 on the same
laptop, alternated in the same conditions, llama.cpp b12977 read a 512-token prompt at 45-50 tok/s
with two layers of experts in VRAM (`-ncmoe 38`) and generated at 9-10 tok/s.

**Other changes.**
- A Vulkan prompt pass longer than 256 tokens with experts in VRAM (Qwen4, Inkling) no longer
  writes past the end of a per-token array.
- `--bench` also measures the prompt again after the generation, with the expert cache filled as
  in a chat's next turn.

Every model gives the same answers and the same CPU perplexities as in v0.9.2. On Vulkan, Qwen4's
perplexity on the license text is 1.2351 (v0.9.2: 1.2330; CPU 1.2347; llama.cpp 1.2368), because
more experts are computed on the GPU; past 2,048 tokens of context (sparse attention) it is the
same as in v0.9.2.

See the README for the full documentation and the measured results.
