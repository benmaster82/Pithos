Pithos is a dependency-free C engine that runs Liquid AI's LFM2.5-24B-A2B, LFM2.5-8B-A1B, LFM3-1.7B,
LFM3-Audio-2B, LFM3-Omni-2B, d1-2B and d1-Omni-2B, and Qwen3.6-35B-A3B, Qwen4-35B-A3B and Inkling 2
Mini (experimental), locally, with a terminal chat, the Pandora web chat, an OpenAI-compatible server
and a terminal agent. This release adds two Liquid AI models that see and hear, LFM3-Omni-2B and
d1-Omni-2B, and videos for the d1 decision models.

## Downloads

| File | For |
|---|---|
| `pithos-0.9.5-windows-x64.zip` | Windows 10 / 11, 64-bit (AVX2, AVX or scalar kernels chosen at run time) |
| `pithos-0.9.5-linux-x64.tar.gz` | Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04+, Debian 12+, RHEL / Rocky 9+, Fedora 35+...) |
| `pithos-0.9.5-linux-arm64.tar.gz` | Linux ARM64 (**experimental**): `pithos` for ARMv8.2 with dot product (Raspberry Pi 5, RK3566 / RK3588, Graviton 2+), `pithos-armv8` for older cores (Raspberry Pi 3 / 4) |
| `SHA256SUMS` | checksums of the archives |

The model is not included: download it as described in the README (LFM3-1.7B is 1.1 GB, the 8B
model 5.2 GB, the 24B model 14.5 GB, LFM3-Audio-2B 1.3 GB with its audio projector, LFM3-Omni-2B
2.0 GB and d1-Omni-2B 2.5 GB with their vision and audio projectors, d1-2B 1.5 GB with its vision
projector, Qwen3.6-35B-A3B 20.5 GB, Qwen4-35B-A3B 23.4 GB in two files, Inkling 2 Mini 11.7 GB, or
8.0 GB for its smallest file), put it in a `models` folder next to the program, then run for
example `pithos --server --open` or `pithos --agent`. On Linux, `bash build.sh
--download-model=lfm3-omni-2b` (or `d1-omni-2b`) fetches and verifies a model and its projector.

The Windows binary is not signed, so SmartScreen may warn about an unknown publisher. The ARM64
binaries passed the kernel tests and a short generation on GitHub's ARM64 runners (Neoverse); they
have not been tried on single-board computers yet. Reports are welcome.

## What's new since v0.9.4.1

**LFM3-Omni-2B: sees, hears and speaks (experimental).** Liquid AI's
[LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) is LFM3-Audio with eyes: one 2B model
that reads text, pictures, videos and speech, and answers in text or in its own voice.

- Pictures go in chat messages as OpenAI's `image_url` parts (PNG or JPEG data URLs), read at their
  own size up to 2 megapixels; from the command line, `--image photo.jpg` (up to 8).
- Videos go as their frames (`{"type": "video", "frames": [...], "fps": 2}`), 2 a second as the
  model's processor reads them.
- Pandora has an attach button for pictures and videos when the model sees; the browser takes a
  video's frames.
- Everything LFM3-Audio does works the same: transcription, translation to English, `--tts` and
  `/v1/audio/speech`, spoken answers.
- On `/talk` the model answers in its own voice in all 18 languages of its speech, Italian included
  (LFM3-Audio speaks English only), and it calls tools while it answers: the time, a calculation, a
  web search, a page, the workspace's files. Only the tools that need no confirmation are used, up
  to 3 steps a turn; Settings turns them off.
- Over the API, a spoken answer with `tools` lets the model choose its first token, as the model
  card does: a tool call ends with `finish_reason` `tool_calls`, otherwise it speaks.

On a 4 GB laptop GPU (Vulkan): a 640 x 480 picture described in 3.2 s, an 11-second recording
transcribed in 1.6 s, text at 58-77 tok/s, speech about twice real time. A spoken answer starts
0.7 s after the request, or about 7 s when it uses a tool first. On the CPU only: 11.8 s, 4.9 s and
22-24 tok/s. The prompts of seven conversations (text, several turns, a picture, two videos, a
recording, all of them together) are the same tokens as those of Liquid's processor, and llama.cpp
gives the same picture description and transcription with the same files.

**d1-Omni-2B: decisions that also hear (experimental).** Liquid AI's
[d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) answers d1-2B's typed questions, with the
probability of every answer.

- The state may also hold recordings (`files`, WAV data URLs or paths with `--decide`).
- A question may be spoken instead of written (an `input_audio` part as its `instructions`).
- The `/decide` page has an Audio card (files or the microphone) and a microphone button on every
  question.
- Checked against Liquid's own Python code on texts, beeps, speech, spoken questions, a picture and
  three videos: the same tokens for every request and the same answers, with probabilities within
  0.01 (0.02 with videos).
- An 11-second recording and 3 questions take 1.2 s on Vulkan, 5.1 s on the CPU.

**Videos for d1-2B and d1-Omni-2B.** A video in `files` is its frames, sampled at 2 a second as
Liquid's processor does. Each pair of frames is one pass of the vision encoder, with its time, and
the `/decide` page's Videos card takes the frames from a file in the browser. The tokens and answers
are those of Liquid's code.

**Other changes**

- The vision encoder reads its pixel limits from the projector.
- `PITHOS_PROMPT_DUMP` writes a request's prompt tokens, to compare them with a reference.

Every other model gives the same answers as in v0.9.4.1. They were compared byte for byte on the CPU
and on Vulkan: LFM2.5-24B and 8B, LFM3-1.7B, LFM3-Audio (transcription and speech), d1-2B, Qwen3.6,
Qwen4, and both Inkling 2 Mini files. LFM3-1.7B and LFM2.5-8B were also compared on Direct3D 12 and
OpenCL.

See the README for the full documentation and the measured results.
