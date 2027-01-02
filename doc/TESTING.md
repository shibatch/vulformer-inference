# Testing and diagnostics

Run the commands from the source directory after the [Quick Start](../README.md#quick-start).
The optional tests use the installed commands under `install/bin`.

## Diagnostics

The Quick Start uses `--loglevel 2 --check all --trace all` for detailed logs,
runtime checks and traces. If you need GPU timing, try `--loglevel 3`.
If the server fails to start at level 3, return to level 2 and mention
the difference in your report.

The default retention policy keeps eight 64 MiB runtime files
per run, separate startup information, and the last abnormal run across
restarts. Open **Status → Diagnostic Logging** to download the current
logs or the retained abnormal run as a compressed ZIP. See the
[crash reporting steps](../README.md#download-logs-and-report-a-crash).
Leave room for the temporary ZIP on the filesystem containing `--log-dir`.
Review the archive for private data before sharing it. Include the model,
command line, GPU and driver versions, and steps to reproduce the issue.
For one file use `--log FILE`, or use `--log -` for stdout. Both include
the same server diagnostics and crash reports as directory logging.
Only `--log-dir` rotates files, preserves the previous abnormal run and
provides ZIP downloads. Direct stderr output stays separate in every mode.
See the [systemd guide](SYSTEMD.md) for journal logging.

To inspect generated tokens, `--top-logits-output FILE` records the three highest logits per token.
The CLI also supports `--logits-output FILE` for full vocabulary scores,
which can produce large files.

## Run the smoke tests

To repeat the checks after the Quick Start, run

```sh
ctest --test-dir build -L public-smoke --no-tests=error --output-on-failure
```

The default suite prepares a pinned tiny Gemma 4 model, checks 32 steps
of command-line inference, then starts the installed server and checks
the Responses API using a native template. It fetches HTML, JavaScript and
CSS for Chat, Translate and Status, reads the Status API, checks that the
throughput stream advances, and verifies a downloaded diagnostic ZIP.
The test compares the server and library versions in the ZIP with
the release's `VERSION` file.
These HTTP checks require no browser and do not execute JavaScript.
The server runs on loopback with a temporary log directory.
Set `-DVULFORMER_SMOKE_ALL_MODELS=ON` to check the CLI with all 18 tiny
models on their supported backends. The first run downloads any missing
models. The [offline archive](USAGE.md#offline-build) covers the default suite.

The tests use Python 3. Set `VULFORMER_LOCAL_ASSET_DIR` before configuring
to reuse fixtures stored under their SHA-256 names. A Vulkan-enabled smoke
run needs an accessible Vulkan device. The test prefers a discrete GPU,
then an integrated GPU, then another Vulkan device such as lavapipe.
To test a specific device, list devices with `./install/bin/vulformer-server --help`
and configure with e.g. `-DVULFORMER_SMOKE_VULKAN_DEVICE=dvulkan:1`.

## Compare logits with a reference

To run the numerical check directly after preparing the Gemma 4 fixture, use

```sh
./install/bin/vulformer-cli -m build/tests/smoke/model/tinygemma4text3m \
  --verify-logits tests/smoke/fixtures/gemma4.json --kv-storage f32
```

The JSON fixture contains prompt token IDs in `tokens` and one `top3` row
per step. Each row lists three `[token_id, logit]` pairs in descending
score order from Transformers in Float32. The CLI compares logits at
those exact IDs and feeds the first reference token into the next step.
This keeps the input history identical even if the model ranks tokens
differently. The CLI reports the maximum absolute error, its zero-based
step and token ID as JSON. It exits with an error if that maximum exceeds
`--logit-tolerance` (default 0.001).

Verification uses F32 KV by default. Reuse the same fixture with
`--kv-storage q10`, `q8` or `q4` to measure quantization error.
For CTest, set e.g. `-DVULFORMER_SMOKE_KV_STORAGE=q10`. By default CTest
uses 0.001 for F32 and the per-model limits in
[tests/smoke/kv_tolerances.json](../tests/smoke/kv_tolerances.json) for quantized KV.
These smoke limits are ten times the largest observed error across CPU and
software Vulkan, rounded up to two significant digits. They detect gross
regressions and do not measure generation quality. Override the CTest limit
with `-DVULFORMER_SMOKE_LOGIT_TOLERANCE=0.1` or pass `--logit-tolerance`
directly to the CLI. The standalone CLI defaults to 0.001 for every format.
