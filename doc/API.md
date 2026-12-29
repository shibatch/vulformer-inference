# HTTP API and C SDK

Start the [Quick Start server](../README.md#quick-start) for generation.
Each instance serves one loaded model and task. Keep `--host 127.0.0.1`
explicit when specifying a port. With `--port` alone the server listens on
all IPv4 interfaces. The server has no built-in client authentication.
The open source edition supports personal use on the same machine only.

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
  after confirmation. The server requires a loopback connection and an HTTP
  Origin matching the local Host and listening port (`localhost`, `127.0.0.1`
  or `[::1]`). It returns 403 if these checks fail. HTTP 202 acknowledges
  the request before cleanup finishes.

## C SDK

The installed headers under `include/vulformer/` define the supported
operations, status codes and ownership contracts. Set `CMAKE_PREFIX_PATH`
to the installation prefix and link your existing target in CMake.

```cmake
find_package(Vulformer CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Vulformer::vulformer)
```
