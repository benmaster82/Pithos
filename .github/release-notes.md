Pithos is a dependency-free C engine that runs Liquid AI's LFM2.5-24B-A2B, LFM2.5-8B-A1B, LFM3-1.7B,
LFM3-Audio-2B and d1-2B, and Qwen3.6-35B-A3B, Qwen4-35B-A3B and Inkling 2 Mini (experimental),
locally, with a terminal chat, the Pandora web chat, an OpenAI-compatible server and a terminal agent.
This release fixes a crash of Qwen4-35B-A3B on Vulkan with some quantized files.

## Downloads

| File | For |
|---|---|
| `pithos-0.9.4.1-windows-x64.zip` | Windows 10 / 11, 64-bit (AVX2, AVX or scalar kernels chosen at run time) |
| `pithos-0.9.4.1-linux-x64.tar.gz` | Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04+, Debian 12+, RHEL / Rocky 9+, Fedora 35+...) |
| `pithos-0.9.4.1-linux-arm64.tar.gz` | Linux ARM64 (**experimental**): `pithos` for ARMv8.2 with dot product (Raspberry Pi 5, RK3566 / RK3588, Graviton 2+), `pithos-armv8` for older cores (Raspberry Pi 3 / 4) |
| `SHA256SUMS` | checksums of the archives |

The model is not included: download it as described in the README (LFM3-1.7B is 1.1 GB, the 8B
model 5.2 GB, the 24B model 14.5 GB, LFM3-Audio-2B 1.3 GB with its audio projector, d1-2B 1.5 GB
with its vision projector, Qwen3.6-35B-A3B 20.5 GB, Qwen4-35B-A3B 23.4 GB in two files, Inkling 2
Mini 11.7 GB, or 8.0 GB for its smallest file), put it in a `models` folder next to the program,
then run for example `pithos --server --open` or `pithos --agent`.

The Windows binary is not signed, so SmartScreen may warn about an unknown publisher. The ARM64
binaries passed the kernel tests and a short generation on GitHub's ARM64 runners (Neoverse); they
have not been tried on single-board computers yet. Reports are welcome.

## What's new since v0.9.4

A bug-fix release for Qwen4-35B-A3B on Vulkan
([issue #5](https://github.com/benmaster82/Pithos/issues/5)).

**Qwen4 quants with mixed expert types no longer crash on Vulkan.** On a discrete GPU Pithos keeps
the most used routed experts in VRAM, and that cache only read the expert types of the UD-IQ2_XXS
file. Other files mix types per layer: UD-Q4_K_M keeps experts in IQ4_XS, Q4_K, Q5_K and Q6_K. With
a type it could not read, the cache's slot size stayed 0 and Pithos stopped at start-up with an
integer division by zero, right after the `model:` line. Now the types the GPU kernels do not read
directly (IQ4_XS, Q5_K) go up converted to Q8_0, as Inkling 2 Mini's experts already do, and if a
type still cannot be read, the experts stay on the CPU instead. Until now `PITHOS_VK_NOEXP=1` was
the workaround.

Q8_0 takes more room than the original 4-5 bits, so with these files fewer experts fit in VRAM.
Answers and speeds of the other models are those of v0.9.4; see the
[v0.9.4 notes](https://github.com/benmaster82/Pithos/releases/tag/v0.9.4) for opencode.

See the README for the full documentation and the measured results.
