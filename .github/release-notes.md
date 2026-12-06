Pithos is a dependency-free C engine that runs Liquid AI's LFM2.5-24B-A2B, LFM2.5-8B-A1B, LFM3-1.7B,
LFM3-Audio-2B and d1-2B, and Qwen3.6-35B-A3B, Qwen4-35B-A3B and Inkling 2 Mini (experimental),
locally, with a terminal chat, the Pandora web chat, an OpenAI-compatible server and a terminal agent.
This release makes Pithos an engine for the opencode coding agent.

## Downloads

| File | For |
|---|---|
| `pithos-0.9.4-windows-x64.zip` | Windows 10 / 11, 64-bit (AVX2, AVX or scalar kernels chosen at run time) |
| `pithos-0.9.4-linux-x64.tar.gz` | Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04+, Debian 12+, RHEL / Rocky 9+, Fedora 35+...) |
| `pithos-0.9.4-linux-arm64.tar.gz` | Linux ARM64 (**experimental**): `pithos` for ARMv8.2 with dot product (Raspberry Pi 5, RK3566 / RK3588, Graviton 2+), `pithos-armv8` for older cores (Raspberry Pi 3 / 4) |
| `SHA256SUMS` | checksums of the archives |

The model is not included: download it as described in the README (LFM3-1.7B is 1.1 GB, the 8B
model 5.2 GB, the 24B model 14.5 GB, LFM3-Audio-2B 1.3 GB with its audio projector, d1-2B 1.5 GB
with its vision projector, Qwen3.6-35B-A3B 20.5 GB, Qwen4-35B-A3B 23.4 GB in two files, Inkling 2
Mini 11.7 GB, or 8.0 GB for its smallest file), put it in a `models` folder next to the program,
then run for example `pithos --server --open` or `pithos --agent`.

The Windows binary is not signed, so SmartScreen may warn about an unknown publisher. The ARM64
binaries passed the kernel tests and a short generation on GitHub's ARM64 runners (Neoverse); they
have not been tried on single-board computers yet. Reports are welcome.

## What's new since v0.9.3

**Pithos as the engine of opencode.** [opencode](https://opencode.ai), an open-source coding agent
for the terminal, works with the Pithos server as it is: streaming, tool calls and prompt reuse. The
folder `opencode` (in the repository and in the archives) has a ready-made configuration, and the README the three steps
(start the server with `--ctx 32768`, copy the two files into your project, run `opencode`). It
replaces opencode's long instructions with short ones and turns off four tools a local model does
not need: about 4,600 prompt tokens instead of 17,000.

Tested with opencode 1.14.25 on a 6-core laptop with 16 GB of RAM and a 4 GB laptop GPU (Vulkan):

| Model | Task | Result |
|---|---|---|
| Qwen4-35B-A3B UD-IQ2_XXS | fix a bug in a function | fixed with opencode's `edit` and checked by running it: 3.5 min |
| | add a function and its tests (`unittest`), run them | done, 7 tests pass: 2 min |
| | add a function, after a server restart | done and checked: 1 min (4,551 of 4,584 tokens reused from disk) |
| Inkling 2 Mini UD-IQ1_M | fix a bug in a function | fixed through `bash` and `sed`; the first step took 4 min |
| LFM2.5-8B-A1B | fix a bug in a function | not fixed: wrong argument names in the tool calls |

With Qwen4 the prompt was read at about 37 tok/s and the answers written at 11-15 tok/s.

**A new conversation reuses the agent's instructions after a restart.** A stored conversation now
always keeps the checkpoint where the first user message starts, after the system prompt and the
tools that every conversation of an agent shares. Before, with Inkling (whose tools come in a
message of their own and whose checkpoints are large) the file kept the one after the tools but not
the one after the system prompt, and a new opencode session read about 6,000 tokens again. A new
conversation that starts from that point is stored in a file of its own instead of replacing the
previous one.

**Other changes.**
- Windows: when the system refuses to map a model for lack of memory, it is read into memory
  instead (`PITHOS_NO_MMAP=1` forces it), with one copy shared by the parts of the engine that open
  the same file. This was the error on an Xbox Series S
  ([issue #4](https://github.com/benmaster82/Pithos/issues/4)).
- A model that cannot be opened now says why, e.g. `cannot open/map 'model.gguf' (open: Windows
  error 32, the file is in use by another process)`.

The computation itself is unchanged: answers and speeds are those of v0.9.3.

See the README for the full documentation and the measured results.
