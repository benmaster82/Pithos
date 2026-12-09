# Contributing to Pithos

Thank you for your interest in Pithos. This guide explains how to report problems, share
measurements from your hardware, and propose changes to the code or the documentation.

Pithos is a dependency-free C inference engine. It runs a fixed list of model families on the CPU,
or on a GPU through Vulkan, Direct3D 12 or OpenCL, on Windows, Linux and the Xbox. Two principles
shape every decision, and contributions are reviewed against them:

- **No new dependencies.** The engine builds with a C compiler and nothing else. GPU APIs are
  loaded at run time (`vulkan-1.dll`, `d3d12.dll`, `OpenCL.dll` and their Linux equivalents), and
  generated files are committed so that a normal build needs no extra tools.
- **Measured, not assumed.** Numerical changes are checked against a reference, and speed claims
  come with before-and-after numbers on named hardware.

## Ways to contribute

| You can | Where |
|---|---|
| Report a bug or a crash | [Issues](https://github.com/benmaster82/Pithos/issues) |
| Share results from your CPU, GPU or console | [Issues](https://github.com/benmaster82/Pithos/issues), one per device |
| Suggest a feature or a model family | [Issues](https://github.com/benmaster82/Pithos/issues), before writing code |
| Fix the documentation | Pull request |
| Fix a bug or improve performance | Pull request, ideally after an issue |

Reports from hardware we do not have are among the most useful contributions. The Xbox Series S
support and the first measurements on an AMD GPU both came from users' reports
([#4](https://github.com/benmaster82/Pithos/issues/4), [#5](https://github.com/benmaster82/Pithos/issues/5)).

## Reporting a bug

Please include:

1. **The version and the machine.** The first line Pithos prints, for example
   `Pithos 0.9.4.1 | CPU: ... | 6 core / 12 thread | RAM 15.8 GB`, plus the operating system.
2. **The GPU**, if one is involved: the output of `pithos --list-gpus`.
3. **The model file name** exactly as downloaded (for example `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`).
   The quantization matters: files of the same model can use different tensor types.
4. **The full command line** and any `PITHOS_*` environment variables you set.
5. **The complete output**, from the first line to the error. For a crash on Windows, the
   exception code and fault offset from the Event Viewer help a lot.
6. **What you expected** and what happened instead.

Narrowing the problem down speeds up the fix. Useful checks:

- `--cpu` instead of the GPU: does the CPU path work?
- `--gpu vulkan`, `--gpu d3d12` or `--gpu opencl`: does another backend work?
- The variables in the README's
  [Diagnostic environment variables](README.md#diagnostic-environment-variables) section turn off
  single features (for example `PITHOS_VK_NOEXP=1` keeps the routed experts on the CPU).

For the Xbox app, attach `pithos.log` from the app's `LocalState` folder and say whether the app
runs in Game or App mode.

## Sharing measurements

Use the built-in benchmark, so that results are comparable:

```
pithos -m MODEL.gguf --bench 512,128
```

Post the whole output with the model file name, the backend (`--cpu` or `--gpu ...`), the GPU
driver version, and the free RAM shown in the first line. If you can, run the same command with
`--cpu` too: the comparison on the same machine is what tells us whether a GPU path should be the
default there.

## Suggesting a feature or a model

Please open an issue before starting large work, so that we can agree on the approach first.
For a new model family, the issue should link the model card and a GGUF file. Supporting a
family takes a CPU implementation validated against a reference (llama.cpp or the model's own
PyTorch code), then the GPU paths.

## Development

### Building

**Windows** (gcc from MSYS2, or MSVC found automatically):

```
build.cmd            :: build\pithos.exe
build.cmd test       :: also the test programs
build.cmd msvc test  :: the same with MSVC
```

**Linux and WSL:**

```
bash build.sh --test   # builds and runs the shell tests
make -j test           # or directly with make
```

macOS and other platforms use `make`. The README's [Building](README.md#building) section has
the details, including the ARM64 builds. The Xbox app has its own build in `xbox/build.cmd`, described in
[Building the app](README.md#building-the-app).

### Generated files

Some sources are embedded or compiled into committed headers. Edit the source, regenerate, and
commit both:

| Source | Generated | Command |
|---|---|---|
| `web/index.html`, `web/talk.html`, `web/decide.html`, `src/kernels.cl` | `src/webui_html.h`, `src/talk_html.h`, `src/decide_html.h`, `src/kernels_cl.h` | `python tools/embed.py` |
| `src/kernels_dx.hlsl`, `src/kernels_dx_token.hlsl` | `src/kernels_dx.h` | `tools\dx_shaders.cmd` (needs `fxc` from the Windows SDK) |
| the same HLSL files | `src/kernels_vk.h` | `tools\vk_shaders.cmd` or `tools/vk_shaders.sh` (needs `dxc` with SPIR-V support) |

### Tests

Run the tests that cover what you changed. The full list, with the expected results, is in the
README's [Validation](README.md#validation) section. The most common ones:

| Change | Check |
|---|---|
| CPU kernels, quantization | `build\test_kernels.exe MODEL` |
| Vulkan | `build\test_vk.exe MODEL` |
| Direct3D 12 | `build\test_dx.exe MODEL` |
| OpenCL and VRAM experts | `build\test_gpu.exe MODEL` |
| Model code | `--ppl FILE` before and after, on CPU and GPU, against `llama-perplexity` when the model is new |
| Server, chat template, streaming | `python tests/test_server.py` with the server running |
| Agent tools and MCP | `build\test_shell.exe` (from an empty folder) and `python tests/test_tools.py` |
| Speed | `--bench 512,128` before and after, on the same machine |

At least one short generation should still give a sensible answer on every backend you touched,
for example `-p "What is the capital of France? Answer in one word."`.

## Pull requests

- **One topic per pull request.** A bug fix, a feature or a documentation change, not all three.
- **Describe how you tested it:** the commands, the model files, the hardware, and the numbers
  before and after for performance work.
- **Match the surrounding code.** C11, the existing naming and formatting, and comments that
  explain *why* rather than *what*, as in the files you are editing. Keep the build free of warnings
  with `-Wall -Wextra`.
- **Keep the repository lean.** No new dependencies, no vendored libraries, no convenience
  scripts that duplicate what the README explains.
- **Update the documentation** when behavior changes: the README for users, and `ROADMAP.md` when
  an item is done or a new one is planned.
- **Keep line endings as they are.** Shell scripts and `models.tsv` use LF (see `.gitattributes`).

Releases are built by GitHub Actions when a version tag is pushed. They build on Windows x64, Linux
x64 and Linux ARM64 and run the kernel tests and a short generation, so please make sure your
change builds on the platforms it affects.

## Security

If you find a security problem, such as a way for a web page or an API request to run commands or
read files outside the agent's workspace, please do not open a public issue. Report it privately
through **Security → Report a vulnerability** on the repository page, with the steps to reproduce
it.

## License

Pithos is released under the [MIT License](LICENSE). By contributing, you agree that your
contributions are licensed under the same terms.
