Pithos is a dependency-free C engine that runs Liquid AI's LFM2.5-24B-A2B, LFM2.5-8B-A1B, LFM3-1.7B,
LFM3-Audio-2B and d1-2B, and Qwen3.6-35B-A3B and Inkling 2 Mini (experimental), locally, with a terminal
chat, the Pandora web chat, an OpenAI-compatible server and a terminal agent. This release is about
the agents: the first answer comes sooner, they answer in your language and keep your file names,
and the terminal agent has a new start-up banner and a reasoning control.

## Downloads

| File | For |
|---|---|
| `pithos-0.9.1-windows-x64.zip` | Windows 10 / 11, 64-bit (AVX2, AVX or scalar kernels chosen at run time) |
| `pithos-0.9.1-linux-x64.tar.gz` | Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04+, Debian 12+, RHEL / Rocky 9+, Fedora 35+...) |
| `pithos-0.9.1-linux-arm64.tar.gz` | Linux ARM64 (**experimental**): `pithos` for ARMv8.2 with dot product (Raspberry Pi 5, RK3566 / RK3588, Graviton 2+), `pithos-armv8` for older cores (Raspberry Pi 3 / 4) |
| `SHA256SUMS` | checksums of the archives |

The model is not included: download it as described in the README (LFM3-1.7B is 1.1 GB, the 8B
model 5.2 GB, the 24B model 14.5 GB, LFM3-Audio-2B 1.3 GB with its audio projector, d1-2B 1.5 GB
with its vision projector, Qwen3.6-35B-A3B 20.5 GB, Inkling 2 Mini 11.7 GB, or 8.0 GB for its
smallest file), put it in a `models` folder next to the program, then run for example
`pithos --server --open` or `pithos --agent`.

The Windows binary is not signed, so SmartScreen may warn about an unknown publisher. The ARM64
binaries passed the kernel tests and a short generation on GitHub's ARM64 runners (Neoverse); they
have not been tried on single-board computers yet. Reports are welcome.

## What's new since v0.9.0

**The first answer comes sooner.** An agent's system prompt and tool list are a few thousand tokens
that every request starts with. They are now prepared before you ask anything, and kept on disk:

- **Pandora** sends them once as soon as the tools are ready (the **Agent** button shows
  "preparing N%"); the first message reuses them, also after a server restart. On the 24B with a
  4 GB laptop GPU: about 4 s instead of over a minute.
- **The terminal agent** prepares them while you type the first task.
- **The same every day, in every folder**: the date and the working folder moved from the system
  prompt into the first message, so the prefix no longer changes overnight or from one project to
  the next. With Inkling 2 Mini, 2,900 tokens were reused in another folder after a restart.
- **Shorter**: tool descriptions trimmed and the shell's syntax rules moved next to `run_command`
  (3,213 → 2,971 tokens for the terminal agent).
- **Prompt reuse** keeps the checkpoint at the end of the first message in every stored
  conversation, so models with large checkpoints (Inkling 2 Mini: 164 MB) reuse the system prompt
  in new conversations too; a request that adds fewer than 64 tokens (such as the warm-up) writes no
  file.

**Your language, your names.** The agents' own notes (date, folder, mode) now come before your
words, and the names in a request that look like files, paths or functions (`somma.ps1`,
`docs/note.md`, `saluta(nome)`) are repeated to be used exactly as written. Models that reason in
English used to answer Italian tasks in English and translate names while restating the task
(`somma.ps1` became `sum.ps1`); with LFM2.5-24B and 8B, Italian tasks now get Italian answers and
the files keep their names.

**Terminal agent.**
- A new banner: the Pandora mark in white beside the name, version, system, folder and mode.
- `/reasoning high|medium|low|off` (or `--reasoning`) sets how much the model reasons before it
  acts, and a counter shows the reasoning tokens and seconds (`thinking... 85 tokens, 18 s`). With
  Inkling 2 Mini, `low` halved the reasoning of a short task (208 tokens and 37 s, then 99 and 20).
- `write_file` saves PowerShell scripts with accented text as UTF-8 with BOM, so Windows PowerShell
  5.1 prints `è` and not `Ã¨`.

The inference code is unchanged since v0.9.0.

See the README for the full documentation and the measured results.
