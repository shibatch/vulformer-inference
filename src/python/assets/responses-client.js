import { createParser } from "./vendor/eventsource-parser.js";

const MODEL_KEY_BYTES_LIMIT = 512;
const MODEL_DISPLAY_NAME_BYTES_LIMIT = 256;
const MODEL_INFO_RESPONSE_BYTES_LIMIT =
  6 * (MODEL_KEY_BYTES_LIMIT + MODEL_DISPLAY_NAME_BYTES_LIMIT) +
  new TextEncoder().encode('{"modelKey":"","modelDisplayName":"","imageInput":true,"codingAgent":true}').byteLength;
const DIAGNOSTIC_RESPONSE_BYTES_LIMIT = 4 * 1024;

export function utf8Bytes(value) {
  return new TextEncoder().encode(String(value ?? "")).byteLength;
}

function validateGenerationModes(value) {
  if (!Array.isArray(value) || value.length === 0) {
    throw new Error("Generation modes must be a nonempty array.");
  }
  const ids = new Set(["chat"]);
  for (const mode of value) {
    if (!mode || typeof mode !== "object" || typeof mode.id !== "string" ||
        !mode.id.trim() || ids.has(mode.id) ||
        typeof mode.label !== "string" || !mode.label.trim() ||
        ["textInput", "imageInput", "textOutput", "imageOutput"]
          .some(key => typeof mode[key] !== "boolean") ||
        (Object.hasOwn(mode, "textInputHint") &&
          (!mode.textInput || typeof mode.textInputHint !== "string")) ||
        (!mode.textInput && !mode.imageInput) || (!mode.textOutput && !mode.imageOutput)) {
      throw new Error("The service returned an invalid generation mode.");
    }
    ids.add(mode.id);
  }
  return value;
}

function validateModelInfo(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("Model information must be a JSON object.");
  }
  const keys = Object.keys(value);
  if (
    !keys.includes("modelKey") ||
    !keys.includes("modelDisplayName") ||
    keys.some((key) => !["modelKey", "modelDisplayName", "imageInput", "codingAgent", "textGeneration", "generationModes"].includes(key)) ||
    ["imageInput", "codingAgent", "textGeneration"].some(key =>
      keys.includes(key) && typeof value[key] !== "boolean")
  ) {
    throw new Error("Model information has an invalid shape.");
  }
  for (const [field, maximum] of [
    ["modelKey", MODEL_KEY_BYTES_LIMIT],
    ["modelDisplayName", MODEL_DISPLAY_NAME_BYTES_LIMIT]
  ]) {
    if (
      typeof value[field] !== "string" ||
      value[field].trim().length === 0 ||
      utf8Bytes(value[field]) > maximum
    ) {
      throw new Error("Model information contains an invalid value.");
    }
  }
  const generationModes = Object.hasOwn(value, "generationModes")
    ? validateGenerationModes(value.generationModes) : [];
  const textGeneration = value.textGeneration !== false;
  if (!textGeneration && generationModes.length === 0) {
    throw new Error("The service has no generation modes.");
  }
  return { modelKey: value.modelKey, modelDisplayName: value.modelDisplayName,
    imageInput: value.imageInput === true, codingAgent: value.codingAgent === true,
    textGeneration, generationModes };
}

function validateStrongEtag(value) {
  if (
    typeof value !== "string" ||
    value.includes(",") ||
    !/^"vulformer-chat-[0-9a-f]{64}"$/.test(value)
  ) {
    throw new Error("The service returned an invalid model precondition.");
  }
  return value;
}

async function readBoundedResponseText(response, maximumBytes, tooLargeMessage, onActivity) {
  const declared = response.headers.get("Content-Length");
  if (declared !== null) {
    const length = Number(declared);
    if (!Number.isSafeInteger(length) || length < 0) {
      try {
        await response.body?.cancel();
      } catch {
        // The invalid declared length remains authoritative.
      }
      throw new Error("The service returned an invalid response length.");
    }
    if (length > maximumBytes) {
      try {
        await response.body?.cancel();
      } catch {
        // The declared-size violation remains authoritative.
      }
      throw new Error(tooLargeMessage);
    }
  }
  if (!response.body) {
    throw new Error("The service returned a response without a readable body.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let bytesRead = 0;
  let text = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!(value instanceof Uint8Array) || value.byteLength > maximumBytes - bytesRead) {
        await reader.cancel();
        throw new Error(tooLargeMessage);
      }
      if (value.byteLength) onActivity?.();
      bytesRead += value.byteLength;
      text += decoder.decode(value, { stream: true });
    }
    text += decoder.decode();
    return text;
  } catch (error) {
    try {
      await reader.cancel();
    } catch {
      // The original bounded-read failure remains authoritative.
    }
    throw error;
  } finally {
    reader.releaseLock();
  }
}

function fetchModelInfoAttempt(signal) {
  return fetch("/api/chat/info", {
    method: "GET",
    cache: "no-store",
    headers: { Accept: "application/json" },
    signal: signal ?? AbortSignal.timeout(10_000)
  });
}

export async function fetchModelInfo(signal, onActivity) {
  let response;
  try {
    response = await fetchModelInfoAttempt(signal);
  } catch {
    signal?.throwIfAborted();
    response = await fetchModelInfoAttempt(signal);
  }
  onActivity?.(response);
  if (!response.ok) {
    const diagnostic = await readDiagnostic(response);
    const error = new Error(
      requestErrorMessage(diagnostic.code, String(diagnostic.message).slice(0, 512))
    );
    error.code = diagnostic.code;
    throw error;
  }
  if (
    response.headers.get("Content-Type")?.toLowerCase() !==
      "application/json; charset=utf-8" ||
    response.headers.get("Cache-Control")?.toLowerCase() !== "no-store"
  ) {
    throw new Error("The service returned invalid model information.");
  }
  try {
    const etag = validateStrongEtag(response.headers.get("ETag"));
    const raw = await readBoundedResponseText(
      response,
      8 * 1024 * 1024,
      "Model information response is too large.", onActivity
    );
    const model = validateModelInfo(JSON.parse(raw));
    if (!model.generationModes.length && utf8Bytes(raw) > MODEL_INFO_RESPONSE_BYTES_LIMIT)
      throw new Error("Model information response is too large.");
    // Keep the live validator and the persistent conversation binding distinct.
    const binding = response.headers.get("X-Vulformer-Conversation");
    if (binding !== null) {
      if (!/^[a-f0-9]{64}$/.test(binding)) throw new Error("Invalid conversation identity");
      model.conversationKey = binding;
    }
    const task = response.headers.get("X-Vulformer-Task");
    if (task === "embedding" || task === "reranking") {
      const error = new Error(`The current model serves ${task}. Choose a generation model in Models.`);
      error.code = "NUMERICAL_TASK";
      throw error;
    }
    return { model, etag };
  } catch (error) {
    if (error.code === "NUMERICAL_TASK" || (error instanceof Error && error.message.includes("model precondition"))) {
      throw error;
    }
    throw new Error("The service returned invalid model information.");
  }
}

export async function postGenerationMode(mode, input, etag, signal) {
  const response = await fetch("/vulformer/v1/generations", {
    method: "POST",
    headers: { "Content-Type": "application/json", "If-Match": etag },
    body: JSON.stringify({ mode: mode.id, input }),
    signal
  });
  if (!response.ok) {
    const { message } = await readDiagnostic(response);
    throw new Error(message || "Image generation failed.");
  }
  const result = await response.json();
  if (!Array.isArray(result?.output) || !result.output.length)
    throw new Error("The generation service returned no output.");
  return result.output.map(part => {
    if (part?.type === "output_text" && mode.textOutput && typeof part.text === "string")
      return { text: part.text };
    if (part?.type === "output_image" && mode.imageOutput &&
        ["image/png", "image/jpeg"].includes(part.media_type) &&
        typeof part.data === "string" && part.data.length) {
      const bytes = Uint8Array.from(atob(part.data), byte => byte.charCodeAt(0));
      return { image: new Blob([bytes], { type: part.media_type }) };
    }
    throw new Error("The generation response does not match the selected mode.");
  });
}

export async function readDiagnostic(response) {
  try {
    const body = JSON.parse(await readBoundedResponseText(
      response,
      DIAGNOSTIC_RESPONSE_BYTES_LIMIT,
      "Diagnostic response is too large."
    ));
    return {
      code: body?.error?.code || "HTTP_ERROR",
      message: body?.error?.message || `Request failed with HTTP ${response.status}.`
    };
  } catch {
    return { code: "HTTP_ERROR", message: `Request failed with HTTP ${response.status}.` };
  }
}

export function requestErrorMessage(code, fallback) {
  if (code === "ADMISSION_BUSY") {
    const summary = "The service is temporarily busy. Please try again.";
    return fallback && fallback !== "The service is temporarily busy."
      ? `${summary} ${fallback}`
      : summary;
  }
  if (code === "CAPACITY_EXCEEDED") {
    const summary = "This conversation exceeds model or server capacity.";
    return fallback && fallback !== summary ? `${summary} ${fallback}` : summary;
  }
  const messages = {
    SERVICE_NOT_READY: "The service is not ready. Please try again later.",
    BACKEND_FAILURE: "Backend generation failed."
  };
  return messages[code] || fallback;
}

function hasExactKeys(value, required, optional = new Set()) {
  const keys = Object.keys(value);
  return (
    required.size <= keys.length &&
    keys.length <= required.size + optional.size &&
    [...required].every((key) => Object.hasOwn(value, key)) &&
    keys.every((key) => required.has(key) || optional.has(key))
  );
}

const clientItemFields = {
  "response.output_item.added": ["output_index", "item"],
  "response.output_item.done": ["output_index", "item"],
  "response.content_part.added": ["output_index", "item_id", "content_index", "part"],
  "response.content_part.done": ["output_index", "item_id", "content_index", "part"],
  "response.output_text.done": ["output_index", "item_id", "content_index", "text"],
  "response.function_call_arguments.delta": ["output_index", "item_id", "delta"],
  "response.function_call_arguments.done": ["output_index", "item_id", "name", "arguments"]
};

function consumeClientItem(event, state, onToolCall) {
  const { type, output_index: index, item, item_id: id } = event;
  const invalid = () => { throw new Error("The server sent an inconsistent Responses output item."); };
  if (type === "response.output_item.added") {
    if (index !== state.items.length || !item || item.status !== "in_progress" ||
        typeof item.id !== "string" || !item.id || state.items.some(entry => entry.id === item.id))
      invalid();
    if (item.type === "message") {
      if (item.role !== "assistant" || !Array.isArray(item.content) || item.content.length ||
          state.items.some(entry => entry.type === "message")) invalid();
    } else if (item.type === "function_call") {
      if (typeof item.name !== "string" || !item.name ||
          typeof item.call_id !== "string" || !item.call_id || item.arguments !== "" ||
          state.items.some(entry => entry.call_id === item.call_id)) invalid();
      onToolCall?.(item.name, "", item.call_id);
    } else invalid();
    state.items.push({ ...item, done: false });
    return;
  }
  const active = state.items[index];
  if (!active || active.done || active.id !== (item?.id ?? id)) invalid();
  if (type === "response.output_item.done") {
    if (item.type !== active.type || item.status !== "completed" ||
        (item.type === "function_call" &&
         (item.name !== active.name || item.call_id !== active.call_id ||
          item.arguments !== active.arguments || !active.argumentsDone)))
      invalid();
    active.done = true;
    return;
  }
  if (type === "response.function_call_arguments.delta") {
    if (active.type !== "function_call" || active.argumentsDone ||
        typeof event.delta !== "string") invalid();
    active.arguments += event.delta;
    onToolCall?.(active.name, event.delta, active.call_id);
  } else if (type === "response.function_call_arguments.done") {
    if (active.type !== "function_call" || active.argumentsDone ||
        event.name !== active.name || event.arguments !== active.arguments) invalid();
    active.argumentsDone = true;
  } else if (active.type !== "message" || event.content_index !== 0) invalid();
}

function consumeResponsesStreamEvent(data, eventName, state, modelKey,
                                     { onCreated, onDelta, onReasoning,
                                       onToolCall, clientFunctions }) {
  if (state.done) throw new Error("The server sent data after [DONE].");
  if (data === "[DONE]") {
    if (!state.finished || eventName !== undefined) {
      throw new Error("The server sent [DONE] before completion.");
    }
    state.done = true;
    return;
  }
  if (state.finished) throw new Error("The server sent an event after completion.");
  let value;
  try {
    value = JSON.parse(data);
  } catch {
    throw new Error("The server sent malformed event JSON.");
  }
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      value.type !== eventName || value.sequence_number !== state.nextSequence) {
    throw new Error("The server sent an invalid Responses event.");
  }
  const eventFields = {
    "response.created": ["type", "sequence_number", "response"],
    "response.output_text.delta": ["type", "sequence_number", "response_id",
                                   "output_index", "content_index", "delta"],
    "vulformer.reasoning.delta": ["type", "sequence_number", "response_id", "delta"],
    "response.completed": ["type", "sequence_number", "response"],
    "response.failed": ["type", "sequence_number", "response"]
  };
  const itemFields = clientFunctions && Object.hasOwn(clientItemFields, value.type)
    ? clientItemFields[value.type] : null;
  const fields = itemFields ? ["type", "sequence_number", ...itemFields] : eventFields[value.type];
  const optional = clientFunctions && value.type === "response.output_text.delta"
    ? new Set(["item_id"]) : undefined;
  if (!Array.isArray(fields) || !hasExactKeys(value, new Set(fields), optional)) {
    throw new Error("The server sent an unsupported Responses event field.");
  }
  state.nextSequence += 1;
  if (value.type === "response.created") {
    if (state.responseId || value.response?.status !== "in_progress" ||
        value.response?.model !== modelKey ||
        typeof value.response?.id !== "string" || !value.response.id.startsWith("resp_")) {
      throw new Error("The server sent an invalid response identity.");
    }
    state.responseId = value.response.id;
    pageResponseIds.add(state.responseId);
    onCreated?.(state.responseId);
    return;
  }
  if (!state.responseId) throw new Error("The response was not created.");
  if (value.type === "vulformer.reasoning.delta") {
    if (!onReasoning || value.response_id !== state.responseId ||
        typeof value.delta !== "string" || value.delta.length === 0) {
      throw new Error("The server sent an invalid reasoning delta.");
    }
    onReasoning(value.delta);
    return;
  }
  if (itemFields) {
    consumeClientItem(value, state, onToolCall);
    return;
  }
  if (value.type === "response.output_text.delta") {
    const item = state.items[value.output_index];
    const validItem = clientFunctions
      ? item?.type === "message" && !item.done && item.id === value.item_id
      : value.output_index === 0;
    if (value.response_id !== state.responseId || !validItem ||
        value.content_index !== 0 || typeof value.delta !== "string" ||
        value.delta.length === 0) {
      throw new Error("The server sent an invalid text delta.");
    }
    state.text += value.delta;
    onDelta?.(value.delta, state.text);
    return;
  }
  if (value.type === "response.failed") {
    if (value.response?.id !== state.responseId ||
        typeof value.response?.error?.message !== "string") {
      throw new Error("The server sent an invalid failure event.");
    }
    throw new Error(value.response.error.message);
  }
  if (value.type !== "response.completed" ||
      value.response?.id !== state.responseId ||
      value.response.status !== "completed" ||
      !["stop", "length", ...(clientFunctions ? ["tool_calls"] : [])]
        .includes(value.response.vulformer_finish_reason)) {
    throw new Error("The server sent an invalid completion event.");
  }
  const items = value.response.output;
  const output = (clientFunctions ? items?.find(item => item.type === "message")
    : items?.[0])?.content?.[0]?.text ?? "";
  if (clientFunctions) {
    const consistent = Array.isArray(items) && items.length === state.items.length &&
      state.items.every((entry, index) => {
        const item = items[index];
        return entry.done && item?.id === entry.id && item.status === "completed" &&
          item.type === entry.type && (item.type === "message" ||
            (item.name === entry.name && item.call_id === entry.call_id &&
             item.arguments === entry.arguments));
      });
    const calls = consistent ? items.filter(item => item.type === "function_call") : [];
    if (!consistent || (calls.length > 0) !== (value.response.vulformer_finish_reason === "tool_calls"))
      throw new Error("The completed Responses output does not match its stream.");
    state.calls = calls;
  }
  if (typeof output !== "string" || output !== state.text ||
      !Number.isSafeInteger(value.response.usage?.input_tokens) ||
      !Number.isSafeInteger(value.response.usage?.output_tokens) ||
      value.response.usage?.total_tokens !==
        value.response.usage.input_tokens + value.response.usage.output_tokens) {
    throw new Error("The server sent an inconsistent completed response.");
  }
  state.finished = true;
  state.finishReason = value.response.vulformer_finish_reason;
  state.effective = value.response;
}

export function validateEventStreamResponse(response) {
  if (
    response.headers.get("Content-Type")?.toLowerCase() !==
      "text/event-stream; charset=utf-8" ||
    response.headers.get("Cache-Control")?.toLowerCase() !== "no-cache" ||
    response.headers.get("X-Accel-Buffering")?.toLowerCase() !== "no" ||
    !response.body
  ) {
    throw new Error("The service returned an invalid event-stream response.");
  }
}

export function postResponses(body, etag, signal, path = "/v1/responses") {
  return fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "If-Match": etag },
    body,
    signal
  });
}

export const BROWSER_RESPONSE_RETENTION_SECONDS = 60;

const pageResponseIds = new Set();

export async function releaseResponse(id, keepalive = false, signal) {
  const response = await fetch("/v1/responses/" + encodeURIComponent(id), {
    method: "DELETE", keepalive, signal
  });
  if (!response.ok && response.status !== 404) {
    const diagnostic = await readDiagnostic(response);
    throw new Error(diagnostic.message);
  }
  pageResponseIds.delete(id);
  await response.body?.cancel();
}

export function releasePageResponses() {
  // The expiry still covers unannounced IDs and requests the browser cannot send.
  for (const id of pageResponseIds)
    void releaseResponse(id, true).catch(() => {});
  pageResponseIds.clear();
}

export function maintainResponseLease(id, seconds) {
  const path = "/vulformer/v1/responses/" + encodeURIComponent(id) + "/keepalive";
  let timer, renewal;
  const schedule = () => { timer = setTimeout(renew, seconds * 500); };

  async function renew() {
    timer = undefined;
    const attempt = new AbortController();
    renewal = attempt;
    try {
      const response = await fetch(path, { method: "POST", signal: attempt.signal });
      if (renewal === attempt && response.status === 204) schedule();
    } catch {
      // The next Chat turn can reconstruct the conversation if the lease expired.
    } finally {
      if (renewal === attempt) renewal = undefined;
    }
  }

  schedule();
  return {
    pause() {
      clearTimeout(timer);
      timer = undefined;
      renewal?.abort();
      renewal = undefined;
    },
    resume() {
      if (timer === undefined && !renewal) void renew();
    }
  };
}

export async function readResponsesStream(response, options) {
  const { modelKey, onPrefill } = options;
  const state = {
    responseId: null,
    items: [],
    calls: [],
    text: "",
    nextSequence: 0,
    finished: false,
    done: false,
    finishReason: null,
    effective: null
  };
  // Keep failing stream context actionable without copying an entire answer
  // into the error message. JSON quoting makes control characters visible;
  // the existing error renderer treats this diagnostic as plain text.
  const path = response.url ? new URL(response.url).pathname : "/v1/responses";
  const streamError = (message, detail = "") => new Error(
    `${message} [POST ${path}; response_id=${JSON.stringify(state.responseId)}; ` +
    `next_sequence=${state.nextSequence}; detail=${JSON.stringify(detail.slice(0, 256))}` +
    `${detail.length > 256 ? ` (${detail.length} characters, truncated)` : ""}]`
  );
  let prefilling = false;
  function updatePrefill(value) {
    if (value === prefilling) return;
    prefilling = value;
    onPrefill?.(value);
  }
  // Private phase hints and ordinary heartbeat comments have no sequence.
  const parser = createParser({
    onComment(comment) {
      if (!onPrefill || !state.responseId || state.finished || state.text) return;
      if (comment === "vulformer phase=prefilling") updatePrefill(true);
      if (comment === "vulformer phase=generating") updatePrefill(false);
    },
    onEvent(event) {
      try {
        if (event.id !== undefined ||
            (!event.event && event.data !== "[DONE]")) {
          throw new Error("The server sent unsupported event-stream fields.");
        }
        if (event.event === "response.output_text.delta" ||
            event.event === "vulformer.reasoning.delta") updatePrefill(false);
        consumeResponsesStreamEvent(event.data, event.event, state, modelKey, options);
      } catch (error) {
        throw streamError(error.message,
          `event=${event.event ?? "<none>"}; id=${event.id ?? "<none>"}; data=${event.data}`);
      }
    },
    onRetry(milliseconds) {
      throw streamError("The server sent an unsupported event-stream retry field.",
                        `retry=${milliseconds}`);
    },
    onError(error) {
      throw streamError(`The server sent malformed event-stream data (${error.type}).`,
                        error.line ?? error.message);
    }
  });

  const reader = response.body.getReader();
  let endOfStream = false;
  try {
    const decoder = new TextDecoder("utf-8", { fatal: true });
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        endOfStream = true;
        break;
      }
      try {
        if (value.byteLength) options.onActivity?.();
        parser.feed(decoder.decode(value, { stream: true }));
      } catch (error) {
        if (error instanceof TypeError) {
          throw new Error("The server sent invalid UTF-8.");
        }
        throw error;
      }
    }
    try {
      parser.feed(decoder.decode());
    } catch (error) {
      if (error instanceof TypeError) throw new Error("The server sent invalid UTF-8.");
      throw error;
    }
    if (!state.finished || !state.done) {
      throw streamError("The server response ended before finish and [DONE].",
                        `completed=${state.finished}; done=${state.done}`);
    }
    return state;
  } finally {
    if (!endOfStream) {
      try {
        await reader.cancel();
      } catch {
        // The connection may already have closed or been aborted.
      }
    }
    reader.releaseLock();
  }
}
