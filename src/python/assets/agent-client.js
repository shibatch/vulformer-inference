import { createParser } from "./vendor/eventsource-parser.js";
import { readDiagnostic, requestErrorMessage } from "./responses-client.js";

const base = "/vulformer/v1/agent/conversations";

function waitForAgentRetry() {
  return new Promise(resolve => setTimeout(resolve, 250));
}

export function agentRequestId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)),
    byte => byte.toString(16).padStart(2, "0")).join("");
}

async function checked(response) {
  if (response.ok) return response;
  const diagnostic = await readDiagnostic(response);
  const error = new Error(requestErrorMessage(diagnostic.code, diagnostic.message));
  error.code = diagnostic.code;
  error.status = response.status;
  throw error;
}

export class AgentClient {
  #path;
  #key;
  #etag;
  #cursor;

  constructor({ id, key, snapshot }, etag) {
    this.#path = base + "/" + encodeURIComponent(id);
    this.#key = key;
    this.#etag = etag;
    this.#cursor = snapshot.sequence;
    this.settings = { retention_seconds: snapshot.retention_seconds,
      auto_compact: snapshot.auto_compact };
  }

  static async create(input, etag) {
    const response = await checked(await fetch(base, {
      method: "POST", headers: { "Content-Type": "application/json", "If-Match": etag },
      body: JSON.stringify(input)
    }));
    return new AgentClient(await response.json(), etag);
  }

  async request(action = "", { method, body, executor, headers, keepalive, signal } = {}) {
    const requestHeaders = { Authorization: "Bearer " + this.#key, ...headers };
    if (this.#etag) requestHeaders["If-Match"] = this.#etag;
    if (body !== undefined) requestHeaders["Content-Type"] = "application/json";
    if (executor) requestHeaders["Vulformer-Executor-Key"] = executor;
    return checked(await fetch(this.#path + action, {
      method: method ?? (body === undefined ? "GET" : "POST"),
      headers: requestHeaders, body: body === undefined ? undefined : JSON.stringify(body),
      signal, keepalive
    }));
  }

  async settingsUpdate(settings) {
    this.settings = await (await this.request("/settings", { body: settings })).json();
    return this.settings;
  }

  async release(keepalive = false) {
    const response = await this.request("", { method: "DELETE", keepalive });
    await response.body?.cancel();
  }

  async #submit(action, fields) {
    // The operation can be accepted even if the response or its body is lost.
    // Keep an independent JSON snapshot for every attempt to obtain its reply.
    const body = JSON.parse(JSON.stringify({ ...fields, request_id: agentRequestId() }));
    for (;;) {
      try {
        return await (await this.request(action, { body })).json();
      } catch (error) {
        if (!(error instanceof TypeError) && !(error instanceof SyntaxError)) throw error;
        await waitForAgentRetry();
      }
    }
  }

  async start(action, fields) {
    return this.#submit(action, fields);
  }

  async stop(id) {
    await (await this.request("/runs/" + id + "/cancel", { body: {}, keepalive: true })).json();
  }

  async input(id, input) {
    await this.#submit("/runs/" + id + "/input", { input });
  }

  async #read(response, onEvent) {
    if (!response.body || !response.headers.get("Content-Type")?.startsWith("text/event-stream"))
      throw new Error("The agent service returned an invalid event stream.");
    const reader = response.body.pipeThrough(new TextDecoderStream("utf-8", { fatal: true })).getReader();
    const queued = [];
    const parser = createParser({
      onEvent(event) { queued.push(JSON.parse(event.data)); },
      onError(error) { throw new Error("Malformed agent event stream: " + error.message); }
    });
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) return;
        parser.feed(value);
        for (const event of queued.splice(0)) {
          if (event.type === "event.gap" || event.sequence !== this.#cursor + 1) return;
          const terminal = await onEvent(event);
          this.#cursor = event.sequence;
          if (terminal) return terminal;
        }
      }
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  }

  async follow(run, executor, onEvent, signal) {
    let pending = [];
    for (;;) {
      try {
        const { generation } = await (await this.request("/executor",
          { body: {}, executor: executor.key })).json();
        const response = await this.request("/events", {
          executor: executor.key, headers: { "Last-Event-ID": String(this.#cursor),
            "Vulformer-Executor-Generation": String(generation) }
        });
        // On initial attach the stream supplies the call. On reattach Inspect
        // can supply a still-pending call that already crossed the cursor.
        for (const call of pending)
          await executor.fulfill(this, run.id, generation, call, signal);
        pending = [];
        const terminal = await this.#read(response, async event => {
          if (event.run_id !== run.id) return;
          const result = await onEvent(event);
          if (event.type === "tool.call")
            await executor.fulfill(this, run.id, generation, event.data, signal);
          return result;
        });
        if (terminal) return terminal;
      } catch (error) {
        if (!(error instanceof TypeError) && error.code !== "EVENT_GAP" && error.status !== 409)
          throw error;
      }
      let snapshot;
      for (;;) {
        try {
          if (signal.aborted) await this.stop(run.id);
          snapshot = await (await this.request()).json();
          break;
        } catch (error) {
          if (!(error instanceof TypeError) && error.status !== 503) throw error;
          await waitForAgentRetry();
        }
      }
      for (const event of snapshot.items) {
        if (event.sequence <= this.#cursor) continue;
        if (event.run_id === run.id) {
          const terminal = await onEvent(event);
          if (terminal) {
            this.#cursor = event.sequence;
            return terminal;
          }
        }
        this.#cursor = event.sequence;
      }
      if (snapshot.run?.id !== run.id)
        throw new Error("The agent run is no longer available.");
      pending = snapshot.run.pending_calls ?? [];
    }
  }
}
