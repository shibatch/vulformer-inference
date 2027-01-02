# Vulformer Inference

> **Alpha release.** Expect bugs and changes to commands, model support and
> APIs. Save important work and run the smoke tests before using your own model.
> The open source edition is intended for personal use on one computer.
> LAN hosting and shared multi-user deployments are unsupported.

Vulformer is a local LLM inference engine for ordinary PCs and workstations.
**You can start the server without deciding how many requests it will
handle at once.** As new conversations arrive and prompts grow, Vulformer
allocates execution buffers on demand and adjusts how many prompt tokens
it processes at a time to make use of available GPU memory (VRAM).

Vulformer can distribute model layers across NVIDIA, AMD and Intel Vulkan
GPUs, including cards from different vendors in the same machine. By
default the server tries to keep every layer on the GPUs. If the model
and required buffers still exceed the VRAM budget at the minimum prompt
batch width, it runs the smallest necessary group of trailing layers on
the CPU.

During generation, when VRAM runs low, the default adaptive mode moves eligible parts of the
attention cache (KV cache) to system RAM. The CPU handles attention for
those parts while the GPUs continue the rest of the computation.

This lets conversations keep going as memory fills. **Generation usually
slows down gradually as the CPU takes on more work.** Capacity still has
limits. If the model or essential GPU buffers cannot fit, the server may
fail to load the model or decline a new request.

By default, new work is declined when available system RAM falls to
25% of total RAM, with the threshold bounded between 2 and 8 GiB.
Use `--max-ram-mib` to override it. **This is an approximate
admission check.** Vulkan driver allocations are not tracked separately,
and running requests can still grow. Leave extra headroom. See
[System RAM](doc/USAGE.md#system-ram) for limits and examples.

Load a supported GGUF model directly with `vulformer-server` for the browser
interface and HTTP API, or use `vulformer-cli` for command-line generation.
You can also embed Vulformer in an application with the C SDK.

[Quick Start](#quick-start) · [Browser guide](#using-the-browser) · [More features](#more-features) · [Release history](HISTORY.md)

## Supported systems

The supported operating systems are **Ubuntu 22.04, 24.04 and 26.04**.
Testing for this release covers **x86-64 only**. We have not tested macOS
or other CPU architectures.

You can run on the CPU alone or use one or more discrete GPUs with a
Vulkan compute driver. For NVIDIA GeForce, use a **GTX 10 series (Pascal)
or newer** GPU. Older cards generally do not run Vulformer reliably.

**For practical inference speeds, choose a GPU with hardware-accelerated
integer dot products (intdot).** Without intdot, quantized models may load
but run too slowly for interactive use. Check [intdot support](doc/USAGE.md#checking-intdot-support)
on each GPU, even on newer cards.

**Integrated GPUs (iGPUs) are generally unsupported in this alpha.**
They can appear in the device list. On an iGPU-only machine, use the
CPU-only build in step 1 and select `--device cpu` in step 4.

| Discrete GPU | Experience with Vulformer |
| --- | --- |
| NVIDIA GeForce RTX 5060 Ti, Intel Arc A770 | Both passed the installed Gemma 4 smoke test for this release. |
| NVIDIA GeForce GTX 1070 Ti, GTX 1650, RTX 2070, RTX 4060 and NVIDIA L40S | Used in development or reported working by users. |
| AMD Radeon RX 9060 XT | Used in multi-GPU inference. Driver and system configuration can affect stability. |

Support varies by card and driver. A device needs Vulkan
compute, 64-bit shader integers, buffer device addresses and enough usable
memory for its share of the model. A driver can list a device that cannot run
a particular model. See [Vulkan setup and troubleshooting](doc/USAGE.md#vulkan-setup).

## Supported models and files

For a first chat, choose an **instruction-tuned GGUF** with a chat template.
For a Hugging Face (HF) model, point `--model` at the directory containing
the configuration, tokenizer and Safetensors weights. For a split GGUF,
keep the shards together and select the first file.

| Text model family | GGUF | HF Safetensors | Scope |
| --- | :---: | :---: | --- |
| Llama-compatible dense models, SmolLM3 | Yes | Yes | Includes compatible sharded HF models |
| Qwen2, Qwen2.5, Qwen3 | Yes | Yes | Dense models |
| Qwen2 MoE | Yes | — | `qwen2moe` including compatible Qwen1.5 MoE |
| Qwen3 MoE, Qwen3-Next | Yes | Yes | Routed and hybrid models |
| Qwen3.5 | Yes | Yes | Dense text model or the supported text component |
| Qwen 4 MoE | Yes | Yes | Text, including embedded multi-token prediction (MTP) |
| Gemma 2, Gemma 3 | Yes | Yes | Text, including the Gemma 3 text-only HF layout |
| Gemma 4 dense and MoE | Yes | Yes | [Speed up generation with MTP](#gemma-4-with-mtp). Image input on selected dense Unified models has had limited testing. |
| Mixtral and Llama-style MoE | Yes | Yes | Routed Llama GGUF or compatible Mixtral HF layout |
| GPT-OSS | Yes | Yes | Includes original MXFP4/BF16 weights |
| DeepSeek V2 | Yes | Yes | Supported MLA variants |
| DeepSeek V3 | — | Yes | CPU only, single-file F32 |
| DiffusionGemma | — | Yes | CPU serving with F32 KV |

Support depends on the model's configuration, tensor types and device.
Common weight formats include F32, F16, BF16 and GGUF quantizations such as
Q4_K_M, Q5_K_M, Q6_K and Q8_0. A filename alone cannot establish compatibility.
See [weight formats and KV precision](doc/USAGE.md#weight-formats-and-kv-precision)
for mixed quantizations and memory use.

## Quick Start

### 1. Build, install and test

Use a C++20 toolchain, CMake, Ninja, Python 3 and development packages for
OpenSSL, zlib, libpng and libjpeg. The build uses the toolchain's default
linker. LLVM lld is optional.
Vulkan support is enabled by default. Install the Vulkan loader and a driver,
or set `-DVULFORMER_ENABLE_VULKAN=OFF` for a CPU-only build. The build selects
compatible Vulkan headers and glslang or prepares their pinned sources.
On Ubuntu 22.04, select GCC 12 or newer before configuring a fresh build.
See [Ubuntu setup](doc/USAGE.md#ubuntu-setup) for packages and compiler settings.
See [CMake options](doc/USAGE.md#cmake-options) for build and smoke test settings.

**Templarity** formats your conversation into the prompt the model expects,
using its chat template. It handles supported templates directly in C++.
For other templates, you may see a [Python worker](doc/USAGE.md#chat-templates)
running alongside the server. Install Python 3.11–3.14 with `venv` before
building to enable this worker.

The first build and smoke test normally download dependencies and a tiny
test model. For an offline machine, [prepare one portable archive](doc/USAGE.md#offline-build)
on a connected machine first.

Clone the public repository if you have Git installed.

```sh
git clone https://github.com/shibatch/vulformer-inference.git
cd vulformer-inference
```

If you downloaded the 0.2.0 source archive instead, unpack it and enter its directory.

```sh
tar -xzf vulformer-inference-0.2.0.tar.gz
cd vulformer-inference-0.2.0
```

From the source directory, build, install and run the smoke tests.

```sh
cmake -S . -B build -G Ninja -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DVULFORMER_BUILD_SMOKE_TESTS=ON
cmake --build build --parallel
cmake --install build
ctest --test-dir build -L public-smoke --no-tests=error --output-on-failure
```

Wait for **100% tests passed** before loading your own model. The tests
use a pinned tiny Gemma 4 model on CPU and, for a Vulkan build, a Vulkan
device. Subsequent runs reuse the verified local files. If a test fails,
save the CTest output and include it with your bug report along with your
OS, GPU and driver version. See [Diagnostics](doc/TESTING.md#diagnostics) for server logs.

### 2. Download Gemma 4 12B

The smoke test uses a tiny model with random weights. For real conversations,
try Google's [Gemma 4 12B IT QAT Q4_0](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf).

**For a single user, this quantized 12B model is a practical choice even
on a single 8 GB GPU.** The weights leave little VRAM for execution buffers
and the growing KV cache. With the default settings below, Vulformer can
start moving parts of the cache to system RAM quite early in a conversation.
The CPU handles attention for those parts, so generation may gradually slow
as the conversation grows. This trade-off lets you keep chatting even when
the weights, buffers and full cache would no longer fit together in VRAM.

Download `gemma-4-12b-it-qat-q4_0.gguf` (about 6.5 GiB) to `$HOME/models`
from the model page or use `wget` below. Run the commands from the source
directory and keep the same shell open for the remaining steps.

```sh
mkdir -p "$HOME/models"
wget -c -P "$HOME/models" \
  https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/resolve/main/gemma-4-12b-it-qat-q4_0.gguf
MODEL="$HOME/models/gemma-4-12b-it-qat-q4_0.gguf"
```

To use an existing model, skip the download and set `MODEL` to its path.
Chat requires a compatible chat template.

### 3. Choose a Vulkan device

Display the available devices before starting the server.

```sh
./install/bin/vulformer-server --help
```

Scroll to **Available Vulkan devices** at the end of the output. For example,
a machine with two graphics cards and a software Vulkan driver might show

```text
Available Vulkan devices:
  dvulkan:0  Intel(R) Arc(tm) A770 Graphics (DG2) [physical:1]
  dvulkan:1  NVIDIA GeForce RTX 5060 Ti [physical:0]
  ovulkan:0  llvmpipe (LLVM 22.1.2, 256 bits) [physical:2]
```

Find your GPU by name and copy the **first field** on that line for
`--device`. In this example, use `dvulkan:0` for the Intel GPU or
`dvulkan:1` for the NVIDIA GPU. The number in brackets is a separate
physical index. Device ordering can vary between machines.

The prefixes `dvulkan`, `ivulkan` and `ovulkan` identify discrete GPUs,
integrated GPUs and other Vulkan devices, respectively. An `ivulkan` entry
is outside the supported GPU configurations. The llvmpipe entry above
runs in software on the CPU. Use `--device cpu`
for CPU inference. If you omit `--device`, the server prefers a discrete
Vulkan GPU and otherwise uses the CPU.

### 4. Start the server

Replace `dvulkan:0` below with the selector you chose in step 3.
For this alpha release, the examples enable all runtime checks and detailed
traces to help diagnose problems. These options can reduce throughput and
increase log volume.

**Anyone who can connect can switch models or shut down the server.**
There is no login. Keep `--host 127.0.0.1` when specifying a port to
restrict access to this computer. With `--port` alone the server listens
on all IPv4 interfaces (`0.0.0.0`). Omitting both options selects loopback.
An explicit host always takes precedence.

```sh
./install/bin/vulformer-server --model "$MODEL" --device dvulkan:0 \
  --host 127.0.0.1 --port 8080 \
  --log-dir "$HOME/vulformer-logs" --loglevel 2 --check all --trace all \
  --startup-cache-dir "$HOME/.cache/vulformer"
```

Open <http://127.0.0.1:8080/> in a browser on the same machine, select
**Chat** and send a message.

To stop the server, open **Status**, select **Shut down server** at the
bottom and confirm. This interrupts unfinished requests in all tabs.
Closing a tab leaves the server running.

You can also press Ctrl+C in the foreground terminal or run `kill PID`
for a background process, replacing `PID` with the server process ID.
For the [systemd user service](doc/SYSTEMD.md), run
`systemctl --user stop vulformer.service`.

Keep both directory options on subsequent launches. The server writes
diagnostics to `$HOME/vulformer-logs` and reuses compatible Vulkan startup
probes and GEMM tuning results from `$HOME/.cache/vulformer`. The first
launch can take longer while the server measures the GPU.

To distribute layers across two GPUs, use both selectors from your list,
separated by a comma with no spaces. Stop the first server before running
this example on the same port.

```sh
./install/bin/vulformer-server --model "$MODEL" --device dvulkan:0,dvulkan:1 \
  --host 127.0.0.1 --port 8080 \
  --log-dir "$HOME/vulformer-logs" --loglevel 2 --check all --trace all \
  --startup-cache-dir "$HOME/.cache/vulformer"
```

### 5. Generate text in the terminal

For Gemma 4 IT, use `--chat` to format your input as a user message.
The CLI runs on the CPU by default. For GPU inference, see
[command-line generation](doc/USAGE.md#command-line-generation).

```sh
./install/bin/vulformer-cli -m "$MODEL" --chat --no-thinking -i "Once upon a time" -n 32
```

For a base model without a chat template, omit `--chat --no-thinking`
to continue a plain text prompt.

## Gemma 4 with MTP

**For faster text generation with Gemma 4, try multi-token prediction
(MTP).** A small assistant proposes several tokens that the main model
can verify in one pass. This can speed up a single conversation, especially
when generating long replies.

Download the MTP assistant that matches your exact Gemma 4 model and pass
its path with `--mtp-assistant`. For the Gemma 4 12B IT model from step 2,
stop the Quick Start server and run the following command. Adjust the
assistant filename and GPU selector to match your installation.

```sh
./install/bin/vulformer-server \
  --model "$MODEL" \
  --mtp-assistant "$HOME/models/mtp-gemma-4-12B-it-Q4_0.gguf" \
  --device dvulkan:0 --host 127.0.0.1 --port 8080 \
  --log-dir "$HOME/vulformer-logs" --loglevel 2 --check all --trace all \
  --startup-cache-dir "$HOME/.cache/vulformer"
```

Vulformer adjusts the draft length automatically. Check **Status** to see
how many draft tokens the main model accepts. MTP uses extra memory and
may offer less benefit with many simultaneous requests. To compare speeds,
load the model without an assistant. See [MTP settings](doc/USAGE.md#text-generation-and-mtp).

## Using the browser

Open <http://127.0.0.1:8080/> while the server is running.

### Models

To choose a model in the browser, start the server with a model directory.
Replace `$HOME/llm_models` with your own directory.

```sh
./install/bin/vulformer-server --model-dir "$HOME/llm_models" \
  --host 127.0.0.1 --port 8080 \
  --log-dir "$HOME/vulformer-logs" --loglevel 2 --check all --trace all \
  --startup-cache-dir "$HOME/.cache/vulformer"
```

Open **Models** and choose a file or folder from the list on the left.
You can choose a name as soon as it appears, while the server continues
listing folders. Click a name to see its details or find out
why it is unsupported. Choose your device and click **Load**. Verifying the
selected model can take a while on the first load. Select **Rescan**
after adding or replacing files. With `--model` alone, only the configured model is
available. Use both options to load one model and discover others.

Use **Switch model** to change models without restarting the server. **Unload** releases
the current engine while the browser and server remain available.

Conversations stay in the browser. You can read a saved conversation while
another model is loaded. Return to the original model to continue it. The
next message starts a fresh prefill from the saved conversation. See
[model selection and switching](doc/USAGE.md#model-selection-and-switching).

### Chat

Choose **New chat**, type a message and select **Send**. Use **Stop** to
interrupt generation. In **Settings**, lower **Temperature** for more
predictable answers or set **Max output tokens** to limit reply length.
Use **Search sessions** to find an earlier conversation. Its menu lets you
rename it, **Download chat history** or delete it.

**Image input has had limited testing in this alpha.** With a supported
Gemma 4 dense Unified model and its image projector, you can drop a PNG or
JPEG into Chat and ask a question about it. See [image setup](doc/USAGE.md#optional-browser-features).

### Translate

Paste text or drop a UTF-8 text file into **Source text**. Enter a
**Destination language** or use the arrow beside it to see your last ten
languages without clearing the field. Select one by clicking or tapping it,
or use the arrow keys and Enter. Escape keeps your current text.
**Clear local sessions** in Chat settings also clears this language history.
Your last Style selection is kept.
Choose a **Style**.

- **General** translates everyday or technical text.
- **Novel** translates literary prose and dialogue.
- **Explain** describes words, idioms and possible meanings in context.
  For example, enter “We called it a day” and choose Japanese to get a
  dictionary-style explanation in Japanese.

Select **Translate** or **Explain**. Long translations are split into blocks.
**Explain** accepts one block, measured in UTF-8 bytes. Shorten the input
if it exceeds **Block size**. Use **Stop** to keep the text produced so far,
then use the copy button to copy the visible result.

### Status

The lower-right corner shows the release version from `VERSION`.
Please include this version when reporting a problem.

Open **Status** or visit <http://127.0.0.1:8080/status> in another tab.
Check **Active requests** to see which requests are waiting, reading a
prompt (prefill) or generating tokens (decode). The throughput graph separates
prompt processing from answer generation. **Devices** shows which processors
run model layers and hold active KV data. **Memory usage** includes retained
history, so memory can remain in use after a reply finishes.

**Chat template**, just above **Diagnostic Logging**, shows whether Templarity
last formatted a prompt with Native or Python. The counts include startup
checks. Zero Python renders is normal when the native formatter handles
all inputs. **Python support** distinguishes an installed but unused worker
from one that has successfully rendered a prompt. Opening Status does not
start Python. See [worker setup](doc/USAGE.md#chat-templates) if support is unavailable.

### Download logs and report a crash

With logging enabled (`--log-dir` as in the Quick Start), open **Status**
and scroll to **Diagnostic Logging**.

- For the running server, select **Download diagnostic bundle**.
- After a crash, restart the server with the **same log directory**. Open
  **Status → Diagnostic Logging** and select **Download last abnormal run**
  to retrieve the saved logs from the crash.

The server compresses the logs before the download starts. Large logs can
take a few seconds to prepare. Review the ZIP for private information before
sharing it. Include the command, model filename and steps to reproduce the
problem with your report.

## More features

- [User guide](doc/USAGE.md) covers GPU memory, model formats, MTP, image
  input and generation, web search, Coding Playground and batch generation.
- [HTTP API and C SDK](doc/API.md) covers the OpenAI-compatible subset,
  embeddings, reranking and application integration.
- [Testing and diagnostics](doc/TESTING.md) covers additional models,
  device selection, teacher forcing and log collection.

Run `./install/bin/vulformer-server --help` or `./install/bin/vulformer-cli --help`
for the options supported by your build.

## License

Vulformer is released under the [Boost Software License, Version 1.0](LICENSE.txt).
Third-party notices are in [NOTICE.txt](NOTICE.txt).

## Research paper

Naoki Shibata, [*Vulformer: Memory-Adaptive LLM Inference through Joint Buffer Resizing and CPU-GPU Execution*](https://arxiv.org/abs/2612.43328).
Preprint, arXiv:2612.43328, December 2026. [PDF](https://arxiv.org/pdf/2612.43328)

The paper explains how Vulformer redistributes VRAM between the KV cache
and execution buffers as a conversation grows. It also shows how the GPU
can keep working on other requests while the CPU computes attention for
layers whose KV cache has moved to system RAM.
