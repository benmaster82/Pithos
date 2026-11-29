Pithos is a dependency-free C engine that runs Liquid AI's LFM2.5-24B-A2B, LFM2.5-8B-A1B, LFM3-1.7B,
LFM3-Audio-2B and d1-2B, and Qwen3.6-35B-A3B and Inkling 2 Mini (experimental), locally, with a terminal
chat, the Pandora web chat, an OpenAI-compatible server and a terminal agent. This release adds
d1-2B, a decision model that answers typed questions about a text, a JSON record or a photo, with the
probability of every answer, and a page to try it in the browser.

## Downloads

| File | For |
|---|---|
| `pithos-0.9.0-windows-x64.zip` | Windows 10 / 11, 64-bit (AVX2, AVX or scalar kernels chosen at run time) |
| `pithos-0.9.0-linux-x64.tar.gz` | Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04+, Debian 12+, RHEL / Rocky 9+, Fedora 35+...) |
| `pithos-0.9.0-linux-arm64.tar.gz` | Linux ARM64 (**experimental**): `pithos` for ARMv8.2 with dot product (Raspberry Pi 5, RK3566 / RK3588, Graviton 2+), `pithos-armv8` for older cores (Raspberry Pi 3 / 4) |
| `SHA256SUMS` | checksums of the archives |

The model is not included: download it as described in the README (LFM3-1.7B is 1.1 GB, the 8B
model 5.2 GB, the 24B model 14.5 GB, LFM3-Audio-2B 1.3 GB with its audio projector, d1-2B 1.5 GB
with its vision projector, Qwen3.6-35B-A3B 20.5 GB, Inkling 2 Mini 11.7 GB, or 8.0 GB for its
smallest file), put it in a `models` folder next to the program, then run for example
`pithos --server --open`. On Linux, `bash build.sh --download-model=d1-2b` fetches and verifies d1-2B
with its projector.

The Windows binary is not signed, so SmartScreen may warn about an unknown publisher. The ARM64
binaries passed the kernel tests and a short generation on GitHub's ARM64 runners (Neoverse); they
have not been tried on single-board computers yet. Reports are welcome.

## What's new since v0.8.6

**d1-2B: decisions (experimental).** [LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B) is
not a chat model. It reads a state (a text, any JSON value, or nothing) with its pictures and
answers named questions in one forward pass, without generating anything: yes or no, one or several
of your options, a level, a value copied from the state (text, amounts with their currency or unit,
dates in 16 languages), an estimate with its 80% interval, and boxes in the picture. Every answer
has the shape its question asks for and the probability of each possible answer.

```json
{"state": "I was charged twice this month, please refund one of them.",
 "questions": {
   "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
   "team":   {"type": "choice", "instructions": "Which team should handle this?",
              "criteria": {"billing": "Charges, refunds, invoices", "technical": "App or site faults"}}}}
```

- `POST /v1/systemone` on the server, in the format of Liquid's API and of llama-server; from the
  command line, `pithos --decide request.json`.
- **The `/decide` page**: write a state, drop or paste a picture, add questions of any type, and
  see the answers with their probabilities, the values found marked in the text, an estimate's
  interval and the boxes drawn on the photo; it copies the request as JSON or curl. `GET /props`
  now says `"decision": true` for such a model (and `modalities.vision` when its projector is
  loaded), and a chat request to it points to `/decide`.
- **Pictures**: PNG and JPEG files (baseline, progressive, CMYK, interlaced PNG) decoded and resized
  to the same pixels as Python's PIL and torchvision, and LFM3-VL's vision encoder, which runs on
  Vulkan with float kernels (or on the CPU).

On a laptop with a 6-core CPU and a 4 GB GPU:

| d1-2B | Vulkan | CPU only |
|---|---:|---:|
| 9 questions over a 421-token text | 1.4 s | 4.5 s |
| 6 questions over a 1,305-token JSON state | 6.2 s | 23 s |
| a 640 × 480 picture and one question | 2.5 s | 7.9 s |

Checked against Liquid's own Python code and llama.cpp: the same tokens for every request (text,
JSON, pictures); the same answers apart from one box edge (2.8% of the picture) and the ends of
some wide estimates, which move with the 4-bit weights; probabilities within 0.011 of llama.cpp's;
the vision encoder within 1e-5 of Liquid's float32 outputs; the value parser equal to Liquid's on
52,000 test cases. Use the F16 vision projector: the Q8_0 one reads pictures a few percent off.
Videos and spoken questions, which the model also accepts, are not supported yet.

The other models are unchanged: greedy answers are identical to v0.8.6 for LFM3-1.7B (CPU and
Vulkan), LFM2.5-8B (CPU, Vulkan), LFM2.5-24B (CPU, OpenCL, Vulkan, Direct3D 12), LFM3-Audio-2B
(text, speech byte for byte and transcription on the CPU, Vulkan and Direct3D 12), Qwen3.6-35B-A3B
(CPU and Vulkan, also a 2,116-token prompt) and Inkling 2 Mini (UD-IQ1_M and UD-IQ3_XXS, CPU and
Vulkan). The Linux build and its tests were checked on Ubuntu 24.04.

See the README for the full documentation and the measured results.
