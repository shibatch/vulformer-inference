# Vulformer user guide

Start with the [Quick Start](../README.md#quick-start). The server options below
can be added to the launch command in step 4. Restart the server after
changing a model or a startup option.

For automatic startup, see [Running vulformer-server with systemd](SYSTEMD.md).
The example includes clean shutdown, journal logging and the Status ZIP option.

## Ubuntu setup

Install the build tools and development headers on Ubuntu.

```sh
sudo apt-get update
sudo apt-get install build-essential cmake ninja-build git curl wget unzip \
  libssl-dev zlib1g-dev libpng-dev libjpeg-dev libvulkan-dev vulkan-tools \
  python3 python3-venv
```

On Ubuntu 22.04, install `gcc-12` and `g++-12` and run
`export CC=gcc-12 CXX=g++-12` before the first CMake command. Choose a new
build directory if CMake already selected a different compiler. The system
Python on 22.04 can run smoke tests. For templates that need the worker,
also supply Python 3.11–3.14 with its matching `venv` package and pass
`-DTEMPLARITY_FALLBACK_INTERPRETER=/path/to/python` at configure time.

## Offline build

On a connected machine with Python 3.9 or newer and curl, unpack the
standard source release. Keep the original archive next to the extracted
directory. From inside that directory, run one command.

```sh
python3 prepare_offline.py ../vulformer-inference-0.2.0.tar.gz
```

The command downloads and checks the pinned native sources, Vulkan headers,
glslang and default tiny Gemma 4 test model. It reads the original archive
and adds only those verified inputs. It reuses `external/downloads/` on
subsequent runs. Use `--cache PATH` to keep that cache elsewhere.

Transfer the resulting `vulformer-inference-0.2.0-offline.tar.gz` to the
target. Install the system packages above and the GPU driver in advance.
Extract into a fresh directory. CMake finds the packaged cache automatically.

```sh
tar -xzf vulformer-inference-0.2.0-offline.tar.gz
cd vulformer-inference-0.2.0
cmake -S . -B build -G Ninja -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DVULFORMER_BUILD_SMOKE_TESTS=ON -DTEMPLARITY_FALLBACK_POLICY=OFF
cmake --build build --parallel
cmake --install build
ctest --test-dir build -L public-smoke --no-tests=error --output-on-failure
```

This configuration runs the CLI and serves native chat templates offline.
Bring your own model for actual inference. If its template requires the
Python worker, replace the policy option with
`-DTEMPLARITY_FALLBACK_POLICY=REQUIRED`,
`-DTEMPLARITY_FALLBACK_WHEELHOUSE=/path/to/wheelhouse` and
`-DTEMPLARITY_FALLBACK_ALLOW_ACQUISITION=OFF`. Supply the matching Python
interpreter, venv and locked wheels locally. The optional all-model
tests require additional [test data](TESTING.md#run-the-smoke-tests).

## CMake options

Pass `-DNAME=VALUE` when configuring the build. CMake remembers settings in
each build directory. If you configured an earlier version with lld enabled,
pass `-DVULFORMER_USE_LLD=OFF` once to switch back to the default linker.

To keep a CPU-only installation alongside the Vulkan
build from the Quick Start, use separate build and install directories.

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_INSTALL_PREFIX="$PWD/install-cpu" \
  -DVULFORMER_ENABLE_VULKAN=OFF -DVULFORMER_BUILD_SMOKE_TESTS=ON
cmake --build build-cpu --parallel
cmake --install build-cpu
ctest --test-dir build-cpu -L public-smoke --no-tests=error --output-on-failure
```

### Build and install

| Setting | Default | Purpose |
| --- | --- | --- |
| `CMAKE_INSTALL_PREFIX` | Usually `/usr/local` on Linux | Install commands in `bin` under this directory. The Quick Start uses `$PWD/install` so installation needs no root access. |
| `CMAKE_BUILD_TYPE` | `Release` with Ninja | Use `Release` for inference speed or `Debug` to investigate a problem. |
| `VULFORMER_ENABLE_VULKAN` | `ON` | Set to `OFF` for a CPU-only build without Vulkan dependencies. |
| `VULFORMER_BUILD_SHARED` | `ON` | Build the shared Vulformer library. Set to `OFF` for a static Vulformer library. |
| `VULFORMER_USE_LLD` | `OFF` | Use the toolchain's default linker. To opt into LLVM lld with Clang or GCC, install `lld` and set this to `ON`. |
| `VULFORMER_ENABLE_DEBUG` | `OFF` | Enable additional diagnostic code independently of the build type. |
| `VULFORMER_FULL_DEBUG_INFO` | `OFF` | In Debug builds, emit full debug information (`-g`) in place of compact symbols (`-g1`). This increases build size. |

### Installed smoke tests

| Setting | Default | Purpose |
| --- | --- | --- |
| `VULFORMER_BUILD_SMOKE_TESTS` | `OFF` | Set to `ON` as in the Quick Start to register the tests. Install before running CTest. |
| `VULFORMER_SMOKE_ALL_MODELS` | `OFF` | Extend the CLI check from tiny Gemma 4 to all supported smoke fixtures. This downloads more model files. |
| `VULFORMER_SMOKE_VULKAN_DEVICE` | `auto` | Select a specific GPU for the Vulkan test, e.g. `dvulkan:1` from server help. |
| `VULFORMER_SMOKE_KV_STORAGE` | `f32` | Choose `f32`, `q10`, `q8` or `q4` for the CLI comparison. |
| `VULFORMER_SMOKE_LOGIT_TOLERANCE` | `auto` | Keep the supplied limits or specify an absolute error limit for a numerical experiment. |

See [Testing and diagnostics](TESTING.md) for the reference data and limits.
To inspect saved settings without reconfiguring, run `cmake -LAH -N build`
with the appropriate build directory.

### Chat template worker

| Setting | Default | Purpose |
| --- | --- | --- |
| `TEMPLARITY_FALLBACK_POLICY` | `AUTO` | Attempt worker setup when possible. Use `REQUIRED` to fail installation if setup fails or `OFF` for native templates only. |
| `TEMPLARITY_FALLBACK_INTERPRETER` | Auto-detect | Select the Python executable used to prepare the worker. |
| `TEMPLARITY_FALLBACK_WHEELHOUSE` | Unset | Supply a local directory of the required Python wheels. |
| `TEMPLARITY_FALLBACK_ALLOW_ACQUISITION` | `ON` | Set to `OFF` to prevent worker wheel downloads during installation. |

## Vulkan setup

Install a Vulkan driver appropriate for the discrete GPU. On Ubuntu,
`mesa-vulkan-drivers` provides Mesa drivers for supported AMD and Intel
GPUs. For NVIDIA, install the Vulkan driver supplied with the NVIDIA driver.
Check discovery with both commands.

```sh
vulkaninfo --summary
./install/bin/vulformer-server --help
```

If only llvmpipe appears, inference on that device uses the CPU. If only
an integrated GPU appears, choose a CPU-only build for this alpha.
Configure a fresh build with `-DVULFORMER_ENABLE_VULKAN=OFF` and keep
`-DVULFORMER_BUILD_SMOKE_TESTS=ON` to check the CPU installation.

A listed GPU must expose a compute queue, `shaderInt64` and
`bufferDeviceAddress` (core in Vulkan 1.2 or via
`VK_KHR_buffer_device_address`). The runtime also checks storage buffers,
workgroup limits and memory types. A Vulkan version alone does not guarantee
compatibility. The [smoke test](TESTING.md#run-the-smoke-tests) can target
a specific GPU. Test each card separately before combining devices.

### Checking intdot support

**Treat hardware-accelerated integer dot products (intdot) as a practical
requirement for quantized GPU inference.** A device without intdot may
start successfully and still be too slow for interactive generation.

Use the full Vulkan report to check each GPU. The summary omits these
feature fields.

```sh
vulkaninfo | grep -E 'deviceName[[:space:]]*=|shaderIntegerDotProduct[[:space:]]*=|integerDotProduct4x8BitPackedSignedAccelerated[[:space:]]*='
```

Read the fields under each device name.

- `shaderIntegerDotProduct = true` means the driver exposes integer dot
  products to shaders through Vulkan 1.3 or `VK_KHR_shader_integer_dot_product`.
- `integerDotProduct4x8BitPackedSignedAccelerated = true` means the driver
  reports acceleration for packed signed 8-bit dot products. Check this
  separately because a driver can expose the operation through emulation.

If the feature is missing or false, check the driver and choose another
device for interactive use. If only the acceleration flag is false, test
throughput with your model before relying on that device.

## Chat templates

The build reuses available dependency sources and verifies downloaded source
archives. An offline build can use verified originals in `external/downloads/`.

The default `AUTO` policy completes the build and install even when the
optional worker cannot be set up. Text inference and the SDK work without
Python, as does Chat with an eligible native template. Templarity selects
native formatters by exact template content and input. This includes specific
Gemma 4, Qwen3, Qwen2.5, SmolLM3, and legacy Mistral/Mixtral templates.
Vulformer does not download CPython.

Other Jinja templates use the managed worker with CPython 3.11–3.14 and
`venv`. Templarity discovers the interpreter or uses
`TEMPLARITY_FALLBACK_INTERPRETER`. Product installs permit downloading the
exact locked wheels by default. Use
`-DTEMPLARITY_FALLBACK_WHEELHOUSE=/path/to/wheelhouse` for offline preparation
or `-DTEMPLARITY_FALLBACK_ALLOW_ACQUISITION=OFF` to disable downloads.
Set `-DTEMPLARITY_FALLBACK_POLICY=REQUIRED` to make worker setup failures fail
installation. CHAT startup reports the last install reason when it needs an
unavailable worker.

## Weight formats and KV precision

Model files determine weight precision. A GGUF v3 file can mix formats
across layers. For example, a Q4_K_M file can include Q6_K tensors. Check
the architecture and tensor types if a model fails to load, especially for
custom mixes such as UD variants.

- Common GGUF tensor types include F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0,
  Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL and IQ4_XS.
- Vulformer can expand Q1_0, Q2_0, TQ1_0 and TQ2_0 losslessly to Q4_0 at
  load time. Allow more memory than the file size suggests.
- Support for Q2_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
  finite NVFP4 and GPT-OSS MXFP4 depends on the tensor's role and the model.

The KV cache stores attention keys and values for the conversation.
Choose its precision independently with `--kv-storage auto|q4|q8|q10|f32`.
Auto normally selects Q10 for performance and F32 for correctness checks.
Lower bit counts reduce memory use and can change generated text. Model
limits apply. For example, DeepSeek V3 supports F32, Q8 and Q10 on CPU.

## GPU memory and placement

Start with automatic placement and check **Status** during generation.
The default `adaptive` server policy first tries to fit every layer on
the selected Vulkan GPU or GPUs. Without explicit placement rules it can
reduce prompt batch width down to the configured minimum, then place the
shortest necessary suffix of layers on the CPU. Layers sharing KV storage
stay together. The plan includes weights, execution buffers and initial
service allocations. Extra capacity for forecast requests never forces
additional layers onto the CPU. The GPU must still hold its essential
buffers, non-layer tensors and at least one layer group. Explicit layer
or expert placement rules take precedence.

Layer assignments stay fixed for the lifetime of this adaptive service.
Longer prompts and more simultaneous conversations need more KV memory.
With Vulkan, the default adaptive policy can move eligible KV to system RAM.
This can slow generation. Each GPU still needs space for execution buffers.
If the server reports insufficient space for another execution slot, reduce
concurrent requests or free memory on the affected GPU.

| Server option | When to use it |
| --- | --- |
| `--kv-placement adaptive` | Let the server adjust KV residency under memory pressure. |
| `--kv-placement gpu` or `cpu` | Keep KV on the selected type of processor. GPU-only requests can exceed available VRAM. |
| `--kv-placement weight-aligned` | Place KV with the corresponding layer weights. |
| `--kv-placement weight-offload` | Allow eligible layer weights and computation to move to the CPU. |
| `--gpu-admission reject` | Default. Return HTTP 429 when there is insufficient capacity for a new request. |
| `--gpu-admission queue` | With adaptive or GPU-only generation, wait in arrival order for capacity to become available. This can increase time to first token. |
| `--max-ram-mib -4096` | Check available system RAM before accepting work. See [System RAM](#system-ram). |
| `--max-vram-mib -512@dvulkan:1` | Leave 512 MiB free on the second discrete GPU. A positive value sets a ceiling in MiB. |
| `--gpu-memory-mib 8192@dvulkan:0` | Set the model budget for one GPU. Repeat for other devices. |
| `--layer-placement-vram-mib 8192@dvulkan:0` | Adjust the capacity used to distribute layers while retaining the actual memory limit. |
| `--physical-rows`, `--prefill-min-rows`, `--prefill-max-rows` | Control batch width and prompt processing bounds. Wider batches can require more workspace. |
| `--threads` | Set CPU worker count. |

For manual placement, ranges include the first index and exclude the end.
For example, `--cpu-layer-range 0:4` assigns layers 0 through 3 to the CPU.
GPU ranges include a selector, as in `--gpu-layer-range 4:8@dvulkan:0`.
For MoE, use `--cpu-expert-range LAYER:BEGIN:END` or
`--gpu-expert-range LAYER:BEGIN:END@dvulkan:0`.

## System RAM

Both `vulformer-server` and `vulformer-cli` accept `--max-ram-mib N`.
By default on Linux, both decline new work when `MemAvailable` is at or
below 25% of `MemTotal`, with a minimum threshold of 2 GiB and a maximum
of 8 GiB. For example, 16 GiB of usable RAM gives a 4 GiB threshold,
and 64 GiB gives 8 GiB. On systems with 2 GiB or less, specify a smaller
reserve explicitly to allow work.

An explicit nonzero integer in MiB (1,048,576 bytes) replaces the default.
The 2–8 GiB bounds apply only to the automatic threshold.

| Example | When new work is declined |
| --- | --- |
| `--max-ram-mib 16384` | The process resident set (Linux `VmRSS`) is at least 16 GiB. This includes resident model mappings and shared pages. |
| `--max-ram-mib -4096` | Linux estimates that at most 4 GiB is available system-wide (`MemAvailable`). Other applications and reclaimable cache affect this estimate. |

The server checks just before submitting new work, including retries at
the head of the GPU queue. A failed check returns HTTP 503 even with
`--gpu-admission queue`. You can retry after freeing memory. The CLI checks
before a single submission or once per JSONL batch and exits with an error
if the check fails. Missing Linux memory statistics also fail the check.

**Leave a safety margin.** Vulformer does not account separately for GPU
driver allocations. Only their effect on the selected Linux statistic is
visible. Driver memory outside the process can be missing from RSS.
The check samples current usage after model loading. It neither reserves
RAM nor predicts peak usage. Concurrent submissions can pass together,
and running requests can keep growing their CPU KV cache and workspaces.
Model loading, later allocations and other processes can still exhaust
RAM or trigger the OOM killer.

Use `--host-arena-mib` for the separate Vulkan host arena growth budget
and `--max-vram-mib` for device memory. The RAM admission check does not
change either budget.

## Text generation and MTP

Use `--temperature`, `--top-k`, `--top-p` and `--seed` to control sampling.
On supported chat templates, `--reasoning off` disables thinking by default.
Use `-n` to limit generated tokens or `--max-tokens` to cap the total
including the prompt. Choose just one. By default the model supplies the
context limit.

Multi-token prediction (MTP) drafts several tokens for verification.
A compatible Qwen 4 MoE model with embedded MTP weights can use them
automatically. For Gemma 4, supply a matching assistant GGUF or HF
directory with `--mtp-assistant PATH`. Use `--mtp-draft-tokens auto` to
adapt the draft length, a positive integer to request a fixed length, or
`disable` to turn MTP off. Use `--mtp-device dvulkan:0` to select an
assistant GPU. Check **Status** for draft lengths and acceptance.
MTP can speed up Gemma 4 text generation, particularly in a single chat.
It requires additional memory and its speed depends on the workload.
See the [Gemma 4 12B launch example](../README.md#gemma-4-with-mtp).

## Model selection and switching

Use `--model DIR_OR_FILE` to load a model at startup, `--model-dir DIR` to
start with the browser catalog, or both to select an initial model and scan
for alternatives. Use a local directory that you control. Keep the files
unchanged during verification and use. Publish replacements as complete
files and select **Rescan**. The server never downloads, moves or deletes
models.

The server uses the same listener for inference, model management and
shutdown. Any client that can connect can perform all three. Specify
`--host 127.0.0.1` to keep access on this computer when using `--port`.

With `--model-dir` alone, the server starts unloaded. You can select and
load the first available model while the rest of the list fills in.
**Models** lists GGUF filenames and model folder names recursively. It
skips symbolic links and lists a split GGUF once, under its first shard.
Folders help distinguish duplicate names. Type part of a name to filter
the list. Listing and filtering do not open the models.

Select a name to check support and see its details. An unsupported or
unreadable selection leaves the current model running. Select an MTP
assistant or image projector in the base model's settings. **Unchecked
files** are candidates whose role the server has yet to check. Selecting
one checks its role. Choose **None** to clear it. The server verifies
the selected files before unloading a running model.

- Select CPU or one or more GPUs in order. The server checks the same
  execution settings as on the command line. Blank fields inherit applicable
  startup settings. A CPU selection skips GPU placements, GPU memory limits
  and Vulkan startup caching. Change advanced settings under **Execution
  settings**. The browser remembers successful settings for each verified
  model. After a server restart, the first load may be needed to identify
  the model before these settings are available.
- **Load**, **Switch model** and **Reload** show progress in the same tab.
  Check **Status** during a change. **Unload** lets accepted requests finish
  and frees the engine. Cancel an unfinished stream explicitly if necessary.
  Reloading clears the server's saved responses and reusable KV.
- If file verification fails, you can keep using the previous model.
  A failure after teardown leaves the server ready for another load. Read
  the reason, adjust the settings or files, then try again.
- The files and chat settings determine which local transcripts can be
  continued. Changing the device alone does not discard saved messages.
  A new engine cannot continue a previous native response ID. Read
  [the API reference](API.md#local-model-management) for programmatic use.

## Optional browser features

- **Coding Playground**. Add `--coding-playground` with a model that supports
  the required tools. Ask for a small JavaScript app, inspect the changes,
  use **Run** to try it and download the workspace to save the files.
- **Web search**. For supported Gemma 4 configurations, add
  `--search-provider serper --api-key-file PATH`. Keep the private JSON
  file containing the `serper` key outside any shared directory. Search
  sends queries to the provider. Limit searches with `--search-max-calls`
  (default 8). This key is for outbound search only.
- **Image input (experimental)**. This feature has had limited testing.
  For a supported Gemma 4 dense Unified GGUF, supply
  the matching projector with `--mmproj PATH` on CPU or a single GPU.
  Drop a PNG or JPEG into Chat and enter a question about it.
- **Image generation**. Choose a supported image model directory in
  **Models**, or start with `--task image-generation --model PATH`. Enter digits such as `2026` for the digit diffusion model
  or a class ID such as `145` for the class-conditioned consistency model.

## Command-line generation

Use the Quick Start's `MODEL` variable. The CLI defaults to CPU. For a
single chat turn on a discrete GPU, run

```sh
./install/bin/vulformer-cli -m "$MODEL" --execution-backend vulkan \
  --device dvulkan:0 --chat -i "What is a sundial?" -n 64
```

For compatible templates, add `--no-thinking` to disable thinking.
For a batch, pass one JSON object per line with a unique ID and either
text or token IDs.

```sh
printf '%s\n' '{"id":"one","text":"Once upon","max_tokens":32}' > requests.jsonl
./install/bin/vulformer-cli -m "$MODEL" --requests-jsonl requests.jsonl
```

See the [API guide](API.md) for serving requests and
[testing and diagnostics](TESTING.md) for numerical comparisons.
