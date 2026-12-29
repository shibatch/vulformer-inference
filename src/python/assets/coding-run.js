import { attachVerticalResize, downloadBlob } from "./browser-ui.js";
import { CODING_TEST_EVENTS, startCodingSandbox } from "./coding-execution.js";

const status = document.querySelector("#runStatus");
const preview = document.querySelector("#codingPreview");
const tabs = document.querySelector("#codingHtmlTabs");
const workspace = document.querySelector("#codingWorkspace");
const consolePanel = document.querySelector("#codingConsolePanel");
const splitter = document.querySelector("#consoleResizeHandle");
const consoleView = document.querySelector("#codingConsole");
const toggle = document.querySelector("#togglePreview");
const download = document.querySelector("#downloadWorkspace");

let active = null;
let selectedPath = null;
let prefersRunning = true;
let pending = null;
let requestSequence = 0;
let epoch = 0;
let port = null;
const CONSOLE_LINES = 256;
let entries = [];
const testEvents = new BroadcastChannel(CODING_TEST_EVENTS);

function setRunStatus(text, visible = true) {
  status.textContent = text;
  status.hidden = !visible;
}

function addLog(level, text) {
  entries.push(`${level}  ${text}`);
  if (entries.length > CONSOLE_LINES) entries.shift();
  consoleView.value = entries.join("\n");
  consoleView.scrollTop = consoleView.scrollHeight;
}

function previewTarget() {
  return selectedPath ?? tabs.firstElementChild?.dataset.path;
}

function updatePreviewButton() {
  const running = Boolean(active || pending);
  toggle.textContent = running ? "Stop" : "Start";
  toggle.disabled = !running && !previewTarget();
}

// Abandon both a pending snapshot and the currently running one.
function stopPreview() {
  pending = null;
  if (active) {
    active.controller.abort();
    active.sandbox.dispose();
    active = null;
  }
  updatePreviewButton();
}

// Chrome can put sandbox documents from several windows in one renderer.
// Release a stuck preview after an interrupted test, keeping healthy ones.
async function releaseBlockedPreview({ data }) {
  if (data !== "test-interrupted" || !active) return;
  const preview = active;
  if (await preview.sandbox.isResponsive() || active !== preview) return;
  stopPreview();
  setRunStatus("Preview interrupted by an unresponsive HTML test. Select Start to reload.");
}
testEvents.addEventListener("message", releaseBlockedPreview);

// Adopt a snapshot only while its local request is still current.
async function openPreview({ path, html, assets, revision }) {
  stopPreview();
  selectTab(path);
  entries = [];
  consoleView.value = "";
  setRunStatus("Starting preview");
  const controller = new AbortController();
  const run = { path, revision, controller,
    sandbox: startCodingSandbox(preview, { action: "preview", path, html, assets },
      { signal: controller.signal, onLog: addLog })
  };
  active = run;
  updatePreviewButton();
  try {
    await run.sandbox.promise;
    if (active !== run) return;
    setRunStatus("Preview running", false);
  } catch (error) {
    if (active !== run) return;
    stopPreview();
    setRunStatus(error.message);
  }
}

// A stop or later selection invalidates this ID before any reply can start it.
function requestPreview(path) {
  if (!path) return;
  prefersRunning = true;
  const request = ++requestSequence;
  pending = request;
  selectTab(path);
  port.postMessage({ kind: "preview-file", epoch, path, request });
}

function selectTab(path) {
  selectedPath = path;
  let selectedTab = null;
  for (const tab of tabs.children) {
    const selected = tab.dataset.path === path;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected || (!path && tab === tabs.firstElementChild) ? 0 : -1;
    if (selected) selectedTab = tab;
  }
  if (selectedTab) preview.setAttribute("aria-labelledby", selectedTab.id);
  else preview.removeAttribute("aria-labelledby");
  updatePreviewButton();
}

function showHtmlTabs(htmlPaths) {
  const oldPaths = [...tabs.children].map(tab => tab.dataset.path);
  if (htmlPaths.length === oldPaths.length && htmlPaths.every((path, index) => path === oldPaths[index]))
    return;
  tabs.replaceChildren(...htmlPaths.map((path, index) => {
    const tab = document.createElement("button");
    tab.type = "button";
    tab.id = `coding-html-tab-${index}`;
    tab.dataset.path = path;
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-controls", preview.id);
    tab.textContent = path;
    tab.addEventListener("click", () => {
      if (path !== selectedPath || !pending && active?.path !== path) requestPreview(path);
    });
    return tab;
  }));
  tabs.hidden = htmlPaths.length === 0;
  selectTab(selectedPath);
}

tabs.addEventListener("keydown", event => {
  const allTabs = [...tabs.children];
  const index = allTabs.indexOf(event.target);
  if (index < 0) return;
  const positions = {
    ArrowLeft: (index + allTabs.length - 1) % allTabs.length,
    ArrowRight: (index + 1) % allTabs.length,
    Home: 0,
    End: allTabs.length - 1
  };
  if (!Object.hasOwn(positions, event.key)) return;
  event.preventDefault();
  const next = allTabs[positions[event.key]];
  next.focus();
  next.click();
});

// Apply the selected workspace and its settled revisions independently from
// filename updates while the agent is still generating.
function receive({ data }) {
  const selection = data.kind === "select" && data.epoch >= epoch;
  if (selection) {
    stopPreview();
    epoch = data.epoch;
    prefersRunning = true;
    entries = [];
    consoleView.value = "";
    setRunStatus("No preview");
  }
  if (data.epoch !== epoch) return;
  if (selection || data.kind === "files" || data.kind === "refresh") {
    showHtmlTabs(data.htmlPaths);
    const candidate = data.htmlPaths.includes(data.preferredPath) ? data.preferredPath : data.htmlPaths[0];
    if (selection || !data.htmlPaths.includes(selectedPath)) selectTab(candidate ?? null);
    download.disabled = !data.downloadAvailable;
    if (prefersRunning && (selection || data.kind === "refresh")) {
      if (!candidate) {
        stopPreview();
        setRunStatus("No preview");
      } else if (active?.revision !== data.revision) requestPreview(previewTarget());
    }
  } else if (data.kind === "download-availability") download.disabled = !data.downloadAvailable;
  else if (data.kind === "download") downloadBlob(data.blob, data.filename);
  else if (data.kind === "notice") setRunStatus(data.text);
  else if (data.kind === "preview" && data.request === pending) {
    if (data.error) {
      pending = null;
      updatePreviewButton();
      setRunStatus(data.error);
    } else void openPreview(data);
  }
}

function connect(event) {
  if (event.source !== window.opener || event.origin !== location.origin ||
      event.data !== "connect-coding-window" || event.ports.length !== 1) return;
  removeEventListener("message", connect);
  port = event.ports[0];
  port.onmessage = receive;
  window.opener = null;
}
if (window.opener) {
  addEventListener("message", connect);
  window.opener.postMessage("coding-window-ready", location.origin);
}
addEventListener("pagehide", () => {
  stopPreview();
  testEvents.close();
  port?.postMessage({ kind: "closing", epoch });
});
toggle.addEventListener("click", () => {
  if (!active && !pending) {
    requestPreview(previewTarget());
    return;
  }
  prefersRunning = false;
  stopPreview();
  setRunStatus("Preview stopped");
});
download.addEventListener("click", () => port?.postMessage({ kind: "download", epoch }));

function consoleResizeBounds() {
  const style = getComputedStyle(document.body);
  const minimum = Math.ceil(parseFloat(getComputedStyle(consoleView).minHeight));
  const previewMinimum = parseFloat(getComputedStyle(workspace).minHeight);
  const labelHeight = consolePanel.offsetHeight - consoleView.offsetHeight;
  const headerHeight = document.querySelector(".coding-run header").offsetHeight;
  const available = document.body.clientHeight - parseFloat(style.paddingTop) -
    parseFloat(style.paddingBottom) - headerHeight - splitter.offsetHeight - labelHeight;
  return { minimum, maximum: Math.max(minimum, Math.floor(available - previewMinimum)) };
}
attachVerticalResize(splitter, consoleView, document.body, consoleResizeBounds);
