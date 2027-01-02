# HTTP API and C SDK

Start the [Quick Start server](../README.md#quick-start) for generation.
Each instance serves at most one loaded model and task. Keep `--host 127.0.0.1`
explicit when specifying a port. With `--port` alone the server listens on
all IPv4 interfaces. The server has no built-in client authentication.
Any client that can reach it can use the management and shutdown routes.
Keep access limited to the intended user.

When the [system RAM check](USAGE.md#system-ram) blocks a new submission,
the server returns HTTP 503 with `SERVICE_NOT_READY` and a message naming
`--max-ram-mib`. Free memory before retrying. The GPU queue does not wait
for system RAM.

## OpenAI-compatible subset

Use `http://127.0.0.1:8080/v1` as the base URL. The table includes the
`/v1` prefix. Unsupported fields can cause a request error. The legacy
`/v1/completions` endpoint is unavailable.

| Method and path | Purpose |
| --- | --- |
| `GET /v1/models`, `GET /v1/models/{id}` | Identify the loaded model. |
| `POST /v1/chat/completions` | Generate a reply from the supplied message history. |
| `POST /v1/responses` | Generate a response and retain its ID for continuation. |
| `GET /v1/responses/{id}` | Retrieve a retained successful response. |
| `DELETE /v1/responses/{id}` | Release retained history or cancel an active response. |
| `POST /v1/embeddings` | Compute embeddings on a server started with `--task embedding`. |

### Chat Completions

Run the following commands in one shell with curl and Python 3 installed.

```sh
base=http://127.0.0.1:8080/v1
model=$(curl -fsS "$base/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -fsS "$base/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"'"$model"'","messages":[{"role":"user","content":"Say hello."}],"max_completion_tokens":32}'
```

Send the full history each time. Text messages support system, developer,
user and assistant roles. Sampling options include `temperature`, `top_p`
and `seed`. Choose either `max_completion_tokens` or its alias `max_tokens`.
Only one choice is supported. Omit penalties, stop strings and logprobs.

For server-sent events, add `"stream":true` to the JSON and use `curl -N`.
Read the deltas until `[DONE]`. Add `"stream_options":{"include_usage":true}`
for a final usage chunk.

With a compatible model, use `response_format` for text, a JSON object or
a supported named JSON schema. Keep non-text formats separate from tools.
Use `tools`, `tool_choice` and `parallel_tool_calls` for function calls.
The client validates and executes each completed call, then includes the
assistant call and a tool message with the matching `tool_call_id`.

### Responses

```sh
curl -fsS "$base/responses" -H 'Content-Type: application/json' \
  -d '{"model":"'"$model"'","input":"Say hello.","max_output_tokens":32}'
```

Pass the returned `id` as `previous_response_id` with the next user input.
For plain text, `input` accepts a string or user and assistant messages
ending with a user message. Use `max_output_tokens` for the output limit.
Streaming includes `response.created`, `response.output_text.delta` and
a terminal `response.completed` or `response.failed`. For tool use, wait
for successful completion before executing a call. Send a
`function_call_output` item with the same `call_id` and a string `output`.

History is bounded and local to the server process. The default idle
retention is 3,600 seconds. Save the conversation on the client if you
need it after expiry or restart. Release unneeded IDs with DELETE.

### Embeddings

Start the server with `--task embedding` and an embedding model. Fetch
its model ID again. Send `model` and `input` with a string, token IDs or a
homogeneous batch. Options include `dimensions` and `encoding_format`
(`float` or `base64`).

## Vulformer extensions

- With `--task reranking` and a compatible Qwen3 reranker, send `model`,
  `query` and `documents` to `POST /v1/rerank`. Use `top_n` to limit results.
  For one score use `POST /v1/score` with `document` in place of `documents`.
- `POST /vulformer/v1/responses` accepts `retention_seconds` up to the
  server limit. Chat and Translate request 60 seconds. Renew completed
  history with an empty `POST /vulformer/v1/responses/{id}/keepalive`
  (HTTP 204 on success).
- The browser also uses `GET /api/chat/info` and `POST /api/chat`.
  Read runtime data with GET on `/vulformer/v1/status`,
  `/vulformer/v1/throughput`, `/vulformer/v1/runtime-log` and
  `/vulformer/v1/kv-map`. The human-readable view is at `/status`.
  For live throughput, open `GET /vulformer/v1/throughput/stream` with
  EventSource. Each event contains a JSON array of throughput samples.
  The first includes up to 30 completed seconds. Subsequent events deliver
  new samples each second.
- `POST /vulformer/v1/shutdown` requests normal server shutdown and can
  interrupt unfinished requests. Status sends `X-Vulformer-Shutdown: confirm`
  after confirmation. This route also requires an HTTP `Origin` matching the
  request's `Host` and the listening port. It returns 403 if these checks fail.
  HTTP 202 acknowledges the request before cleanup finishes.

## Local model management

Use the same listener as for inference. Browser requests must come from the
server's own origin. Command-line clients can omit `Origin` for the routes
below. Use the server's host name or address and actual port. Request bodies
are JSON objects with `Content-Type: application/json`.

| Operation | Request |
|---|---|
| List model file and folder names | `GET /vulformer/v1/models/files` |
| Check a selection and list available devices | `POST /vulformer/v1/models/inspect` with a `file_id` |
| Verify the entire catalog and list package IDs | `GET /vulformer/v1/models` |
| Read state, phase, current model and last operation outcome | `GET /vulformer/v1/lifecycle` |
| Refresh the local inventory | `POST /vulformer/v1/models/rescan` with `{}` |
| Load or switch | `POST /vulformer/v1/models/load` with an inspected `file_id` or a verified `package_id` |
| Unload after draining accepted work | `POST /vulformer/v1/models/unload` with `{}` |

For example, list the files and set `FILE_ID` to the `file_id` of one
entry in `files`. You can select a listed entry while `scanning` is true.
Check that inspection succeeds before requesting a load.

```sh
url=http://127.0.0.1:8080/vulformer/v1
curl "$url/models/files"
curl -H 'Content-Type: application/json' \
  -d '{"file_id":"'"$FILE_ID"'"}' "$url/models/inspect"
curl -H 'Content-Type: application/json' \
  -d '{"file_id":"'"$FILE_ID"'","settings":{"device":"cpu"}}' "$url/models/load"
curl "$url/lifecycle"
```

Inspect companions in the same way and use `assistant_file_id` or
`projector_file_id`. A rescan replaces file IDs. Inspection returns HTTP
422 for an unsupported or malformed model. Use `GET /vulformer/v1/models`
only if you need verified content IDs for every package. This can read all
model weights. In that case use `package_id` and optional `assistant_id`
and `projector_id` together. Do not mix these two sets of IDs. The
optional `settings` object accepts `device`, `threads`, `task`, `max_vram_mib`,
`kv_placement`, `kv_storage`, `physical_rows`, `prefill_min_rows`,
`prefill_max_rows`, `max_tokens`, `mtp_draft_tokens`, `mtp_device`,
`gpu_admission` and `reasoning`. These take command-line values. Use a
comma-separated device list for multiple GPUs.

Load and unload return HTTP 202 with `session_id` and `operation_id`.
Wait for the same session and a matching `completed_operation_id`.
Check `outcome.code` for zero and `state` for `serving` or `unloaded`.
A nonzero code includes `outcome.reason`. Only the last result is retained.
A concurrent transition returns HTTP 409. For a rescan wait until
`scanning` becomes false on the requested list. A writer holding an exclusive
file lock delays explicit server startup. Once the server is running,
filenames remain visible. Inspection and loads report a busy file. Finish the file transfer and
rescan before loading it. Verification errors leave the previous model
available.

Refresh the inference model ID with `GET /v1/models` after every load.
A model ID, response ID or validator from a previous instance cannot
continue on a replacement. During a switch, HTTP 503 can mean that no model
is accepting new work. An obsolete `If-Match` returns HTTP 412.
An existing Coding Playground stream can still receive the final events
of an admitted generation. You can cancel the active run while the old
model drains. New tool calls and further inference require a serving model.

## C SDK

The installed headers under `include/vulformer/` define the supported
operations, status codes and ownership contracts. Set `CMAKE_PREFIX_PATH`
to the installation prefix and link your existing target in CMake.

```cmake
find_package(Vulformer CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Vulformer::vulformer)
```

The Worker API above works without a Controller. For asynchronous local
model switching, link `Vulformer::controller` and include
`<vulformer/vulformer_controller.h>`. Create one Controller, call
`vulformer_controller_load` and wait for its operation. Read the current
identity with `vulformer_controller_get_info` and pass the entire identity
to `vulformer_controller_submit`. Consume events through the terminal event
for streaming requests, take the result and free the request. A consumer
holding an unfinished request delays unload. Close interrupts outstanding
requests. Free request and Controller handles as described in the header.
