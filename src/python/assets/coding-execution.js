const CONNECTION_PROBE_MS = 8000;
const TEST_EXECUTION_MS = 4000;
const PREVIEW_HEARTBEAT_MS = 750;
const PROBE_CLOCK_MARGIN_MS = 2;
// Only a missed sample pays for the next, longer observation window.
const CONTROLLER_PROBE_WINDOWS_MS = [160, 320, 640];
const SANDBOX_ERROR = "This browser did not verify the coding sandbox. Use a Chromium browser with Connection-Allowlist support.";
const TEST_ISOLATION_ERROR = "Could not verify that Code stayed responsive while preparing the HTML test.";
export const CODING_TEST_EVENTS = "vulformer-coding-test-events";

// Give an offscreen HTML test a viewport so it can measure rendered layout.
function sandboxFrame(title, placement, libraries) {
  const frame = document.createElement("iframe");
  frame.title = title;
  frame.sandbox = "allow-scripts";
  frame.referrerPolicy = "no-referrer";
  frame.hidden = placement === "hidden";
  if (placement === "offscreen") {
    frame.style.cssText = "position:fixed;left:-10000px;top:0;width:960px;height:720px;pointer-events:none;";
    frame.setAttribute("aria-hidden", "true");
  }
  const connection = new MessageChannel();
  const port = connection.port1;
  frame.addEventListener("load", () =>
    frame.contentWindow?.postMessage("connect-coding-sandbox", "*", [connection.port2]), { once: true });
  frame.src = libraries ? "/coding-sandbox?mode=html" : "/coding-sandbox";
  return { frame, port };
}

// Own one sandbox through policy negotiation, execution, and disposal. HTML
// tests verify that Code can still enforce the deadline before dispatching.
export function startCodingSandbox(parent, request, { signal, onLog } = {}) {
  const testing = request.action === "test";
  const computing = request.action === "compute";
  const title = testing ? "Isolated HTML test" : computing ? "Isolated computation" : "Isolated preview";
  const { frame, port } = sandboxFrame(
    title, testing ? "offscreen" : computing ? "hidden" : "visible", !computing);
  let disposed = false;
  let ready = false;
  let probeSentAt;
  let probeStartElapsed;
  const missedProbeSamples = [];
  let startedAt;
  let heartbeat;
  let settle;
  const promise = new Promise((resolve, reject) => { settle = { resolve, reject }; });
  let timer = setTimeout(() => fail(testing && ready ? isolationFailure() : new Error(SANDBOX_ERROR)),
    CONNECTION_PROBE_MS);

  function dispose() {
    if (disposed) return;
    disposed = true;
    clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
    completeHeartbeat(false);
    port.close();
    frame.remove();
  }

  function fail(error) {
    settle.reject(error);
    dispose();
  }

  function abort() {
    fail(signal.reason);
    if (startedAt !== undefined) publishTestInterruption();
  }

  function finishTest(value) {
    settle.resolve(value);
    dispose();
  }

  // Only an interrupted test can leave a different frame retaining the same
  // busy renderer. Run windows check their own preview before discarding it.
  function publishTestInterruption() {
    const channel = new BroadcastChannel(CODING_TEST_EVENTS);
    channel.postMessage("test-interrupted");
    channel.close();
  }

  function beginProbe() {
    probeStartElapsed = undefined;
    probeSentAt = performance.now();
    port.postMessage({ action: "probe", window_ms: CONTROLLER_PROBE_WINDOWS_MS[missedProbeSamples.length] });
  }

  function isolationFailure() {
    const detail = missedProbeSamples.length
      ? `Missed samples (${missedProbeSamples.length}): ${missedProbeSamples.join("; ")}.`
      : "No complete probe was received.";
    return new Error(`${TEST_ISOLATION_ERROR} ${detail}`);
  }

  // The child starts after the controller sends the probe. If the start
  // message returns within one spin duration of that send, the controller
  // ran during the spin. Compare elapsed times without shared clock origins.
  function finishProbe(duration) {
    if (probeStartElapsed >= duration - PROBE_CLOCK_MARGIN_MS) {
      const attempt = missedProbeSamples.length + 1;
      const windowLength = duration.toFixed(1);
      const startElapsed = probeStartElapsed.toFixed(1);
      const endElapsed = (performance.now() - probeSentAt).toFixed(1);
      const sample = `#${attempt}: ${windowLength} ms window, start observed after ${startElapsed} ms, end observed after ${endElapsed} ms`;
      missedProbeSamples.push(sample);
      console.debug("[Vulformer] HTML test controller missed a probe sample.", sample);
      if (attempt < CONTROLLER_PROBE_WINDOWS_MS.length) beginProbe();
      else fail(isolationFailure());
      return;
    }
    clearTimeout(timer);
    startedAt = performance.now();
    timer = setTimeout(() => {
      finishTest({ ok: false, path: request.path, status: "timeout",
        error: "The HTML test exceeded its execution time.", elapsed_ms: Math.round(performance.now() - startedAt) });
      publishTestInterruption();
    }, TEST_EXECUTION_MS);
    port.postMessage(request);
  }

  function completeHeartbeat(responsive) {
    if (!heartbeat) return;
    const { timer, resolve } = heartbeat;
    heartbeat = null;
    clearTimeout(timer);
    resolve(responsive);
  }

  // Use the trusted sandbox port, independent of the generated preview DOM.
  function isResponsive() {
    if (disposed) return Promise.resolve(false);
    if (heartbeat) return heartbeat.promise;
    const { promise, resolve } = Promise.withResolvers();
    heartbeat = { promise, resolve, timer: setTimeout(() => completeHeartbeat(false), PREVIEW_HEARTBEAT_MS) };
    port.postMessage({ action: "preview-ping" });
    return promise;
  }

  port.onmessage = ({ data }) => {
    if (disposed) return;
    if (data?.kind === "ready" && !ready) {
      ready = true;
      if (testing) beginProbe();
      else port.postMessage(request);
    } else if (data?.kind === "blocked") {
      fail(new Error(SANDBOX_ERROR));
    } else if (data?.kind === "failed" || data?.kind === "result" && data.error) {
      fail(new Error(data.error));
    } else if (testing && data?.kind === "probe-start") {
      probeStartElapsed = performance.now() - probeSentAt;
    } else if (testing && data?.kind === "probe-end" && probeStartElapsed !== undefined) {
      finishProbe(data.duration_ms);
    } else if (data?.kind === "preview-pong") {
      completeHeartbeat(true);
    } else if (data?.kind === "test-result" && startedAt !== undefined) {
      finishTest({ path: request.path, ...data.result, elapsed_ms: Math.round(performance.now() - startedAt) });
    } else if (ready && data?.kind === "started" && request.action === "preview") {
      clearTimeout(timer);
      settle.resolve();
    } else if (ready && data?.kind === "result" && computing) {
      settle.resolve({ value: data.value });
      dispose();
    } else if (ready && data?.kind === "log" && typeof data.text === "string") {
      onLog?.(data.level, data.text);
    }
  };
  if (signal?.aborted) abort();
  else {
    signal?.addEventListener("abort", abort, { once: true });
    parent.append(frame);
  }
  return { promise, dispose, isResponsive };
}

// The Code page owns file selection and snapshots. Only the Run window owns
// whether a selected preview is running or stopped.
export class CodingExecution {
  #popup = null;
  #port = null;
  #workspace = null;
  #epoch = 0;
  #onError;
  #canDownload;
  #getDownload;

  constructor({ onError, canDownload, getDownload }) {
    this.#onError = onError;
    this.#canDownload = canDownload;
    this.#getDownload = getDownload;
    window.addEventListener("message", event => this.#connect(event));
  }

  // Epochs prevent requests from the old conversation reading the new files.
  select(workspace) {
    if (workspace === this.#workspace) return;
    this.#workspace = workspace;
    ++this.#epoch;
    this.#publishFiles("select");
  }

  // A direct user gesture is the only entry point that opens a window.
  open() {
    if (this.#popup && !this.#popup.closed) {
      this.#popup.focus();
      return;
    }
    this.#disconnect();
    const width = Math.min(960, window.screen.availWidth);
    const height = Math.min(780, window.screen.availHeight);
    const left = Math.round(window.screenX + (window.outerWidth - width) / 2);
    const top = Math.round(window.screenY + (window.outerHeight - height) / 2);
    this.#popup = window.open("/coding-run", "_blank", `popup,width=${width},height=${height},left=${left},top=${top}`);
    if (!this.#popup) this.#onError("Allow pop-up windows for Vulformer to open the Run window.");
  }

  close() {
    const popup = this.#popup;
    this.#disconnect();
    popup?.close();
  }

  // Expose committed filenames during a turn and defer automatic execution
  // until the caller publishes the settled workspace revision.
  filesChanged(workspace = this.#workspace) {
    if (workspace !== this.#workspace) return;
    this.#publishFiles("files");
  }

  refreshPreview(workspace) {
    if (workspace === this.#workspace) this.#publishFiles("refresh");
  }

  publishDownloadAvailability() {
    this.#port?.postMessage({ kind: "download-availability", epoch: this.#epoch,
      downloadAvailable: Boolean(this.#workspace && this.#canDownload()) });
  }

  #htmlPaths() {
    return (this.#workspace?.inventory() ?? [])
      .filter(({ path, encoding }) => encoding !== "base64" && /\.html?$/i.test(path))
      .map(({ path }) => path);
  }

  async compute(code, files, signal) {
    const sandbox = startCodingSandbox(document.body, { action: "compute", code, files }, { signal });
    try {
      return await sandbox.promise;
    } finally {
      sandbox.dispose();
    }
  }

  // Test the caller's workspace even if the Run window is showing another one.
  async testHtml(workspace, path, testCode, signal) {
    const html = workspace.read(path);
    if (typeof html !== "string" || !/\.html?$/i.test(path))
      throw new Error("HTML testing requires a UTF-8 HTML file.");
    const assets = workspace.previewAssets();
    const sandbox = startCodingSandbox(document.body, { action: "test", path, html, assets, testCode }, { signal });
    try {
      return await sandbox.promise;
    } finally {
      sandbox.dispose();
    }
  }

  #publishFiles(kind) {
    if (!this.#port) return;
    this.#port.postMessage({ kind, epoch: this.#epoch,
      htmlPaths: this.#htmlPaths(), preferredPath: this.#workspace?.previewPath,
      revision: this.#workspace?.revision,
      downloadAvailable: Boolean(this.#workspace && this.#canDownload())
    });
  }

  #connect(event) {
    if (event.source !== this.#popup || event.origin !== location.origin ||
        event.data !== "coding-window-ready") return;
    this.#port?.close();
    const channel = new MessageChannel();
    this.#port = channel.port1;
    this.#port.onmessage = ({ data }) => {
      if (this.#port === channel.port1) this.#receive(data);
    };
    this.#popup.postMessage("connect-coding-window", location.origin, [channel.port2]);
    this.#publishFiles("select");
  }

  // Supply one atomic snapshot only for a still-current Run window request.
  #sendPreview(data) {
    const workspace = this.#workspace;
    const { path, request } = data;
    if (!this.#htmlPaths().includes(path)) {
      this.#port.postMessage({ kind: "preview", epoch: this.#epoch, request,
        error: `Preview file no longer exists: ${path}` });
      return;
    }
    const html = workspace.read(path);
    const assets = workspace.previewAssets();
    workspace.previewPath = path;
    this.#port.postMessage({ kind: "preview", epoch: this.#epoch, request,
      revision: workspace.revision, path, html, assets });
  }

  #receive(data) {
    if (data?.epoch !== this.#epoch) return;
    if (data.kind === "closing") {
      this.#disconnect();
      return;
    }
    if (!this.#workspace) return;
    if (data.kind === "preview-file") {
      this.#sendPreview(data);
    } else if (data.kind === "download" && this.#canDownload()) {
      try {
        this.#port.postMessage({ kind: "download", epoch: this.#epoch, ...this.#getDownload() });
      } catch (error) {
        this.#port.postMessage({ kind: "notice", epoch: this.#epoch, text: error.message });
      }
    }
  }

  #disconnect() {
    this.#port?.close();
    this.#port = null;
    this.#popup = null;
  }
}
