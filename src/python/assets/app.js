import { attachVerticalResize, copyText, downloadBlob, newLocalId, showCapacityError, showErrorDialog, syncIcon } from "./browser-ui.js";
import { openDB } from "/vendor/idb.js";
import { fetchModelInfo, postGenerationMode, postResponses, readDiagnostic, readResponsesStream,
         BROWSER_RESPONSE_RETENTION_SECONDS, maintainResponseLease, releasePageResponses, releaseResponse,
         requestErrorMessage, utf8Bytes, validateEventStreamResponse } from "./responses-client.js";
import { clearLanguageHistory } from "/translation-view.js";
import { initializeViewNavigation } from "/app-shell.js";

let currentResponseLease;
function releaseServerResponse(id) {
  if (!id) return;
  if (currentResponseLease?.id === id) {
    currentResponseLease.keepalive.pause();
    currentResponseLease = undefined;
  }
  void releaseResponse(id).catch(error => {
    showErrorDialog("Could not release server conversation", error.message);
  });
}
function releaseSessionHistory(session) {
  if (!session) return;
  releaseServerResponse(session.responseId);
  releaseServerResponse(session.responsePrefixCandidate);
  session.responseId = null;
  session.responsePrefixCandidate = null;
  session.responseMessageCount = 0;
}
window.addEventListener("pageshow", () => currentResponseLease?.keepalive.resume());

const DB_NAME = "vulformer-oss-sessions";
const DB_VERSION = 3;
const STORE_NAME = "sessions";
const SESSION_UPDATED_AT_INDEX = "updatedAt";
const ATTACHMENT_STORE_NAME = "attachments";
const ATTACHMENT_SESSION_INDEX = "sessionId";
const SCHEMA_VERSION = 3;
const MODEL_KEY_BYTES_LIMIT = 512;
const MODEL_DISPLAY_NAME_BYTES_LIMIT = 256;
const CONVERSATION_BYTES_LIMIT = 8 * 1024 * 1024;
const LOCAL_SESSION_LIMIT = 128;
const LOCAL_RESTORE_BYTES_LIMIT = CONVERSATION_BYTES_LIMIT;
const CHAT_TITLE_MAX = 64;
const NEW_CHAT_TITLE = "New chat";
const ATTACHMENT_FALLBACK_TITLE = "Attachment";
const SIDEBAR_COLLAPSED_KEY = "vulformer.ui.sidebarCollapsed.v1";
const APPEARANCE_KEY = "vulformer.ui.appearance.v1";

const STORAGE_KEYS = {
  sidebarCollapsed: SIDEBAR_COLLAPSED_KEY,
  appearance: APPEARANCE_KEY
};

const THEME_OPTIONS = ["system", "light", "dark"];
const SYSTEM_THEME_QUERY = "(prefers-color-scheme: dark)";
const SEARCH_RESULT_EXCERPT_LIMIT = 80;
const SEARCH_INITIAL_STATUS = "Type to search sessions.";
const SEARCH_NO_MATCHES_STATUS = "No sessions matched your query.";

const chat = document.querySelector("#chat");
const openChatView = document.querySelector("#openChatView");
const openTranslateView = document.querySelector("#openTranslateView");
const chatShell = document.querySelector("#chatShell");
const composerResizeHandle = document.querySelector("#composerResizeHandle");
const promptInput = document.querySelector("#prompt");
const sendButton = document.querySelector("#send");
const addCodingInputButton = document.querySelector("#addCodingInput");
const generationMode = document.querySelector("#generationMode");
const generationModeControl = document.querySelector("#generationModeControl");
const composer = document.querySelector("#composer");
const runWindowButtons = document.querySelectorAll("#openRunWindow, #openRunWindowMobile");
const codingProgress = document.querySelector("#codingProgress");
const compactHistoryButtons = document.querySelectorAll("#compactHistory, #compactHistoryMobile");
const compactHistoryDialog = document.querySelector("#compactHistoryDialog");
let compactDialogSession = null;
let codingExecution = null;
let codingModules = null;
const filesContainer = document.querySelector("#files");
const searchInput = document.querySelector("#sessionSearchInput");
const searchDialog = document.querySelector("#sessionSearchDialog");
const searchResultsList = document.querySelector("#sessionSearchResults");
const searchStatus = document.querySelector("#sessionSearchStatus");
const searchCloseButton = document.querySelector("#sessionSearchClose");
const sidebar = document.querySelector("#sidebar");
const sessionList = document.querySelector("#sessionList");
const sessionListMobile = document.querySelector("#sessionListMobile");
const legacySessionList = document.querySelector("#legacySessionList");
const legacySessionListMobile = document.querySelector("#legacySessionListMobile");
const newChatButton = document.querySelector("#newChat");
const newChatMobileButton = document.querySelector("#newChatMobile");
const searchButtons = document.querySelectorAll("#searchSessionsDesktop, #searchSessionsMobile");
const sessionsToggle = document.querySelector("#sessionsToggle");
const sessionsDialog = document.querySelector("#sessionsDialog");
const sessionsDialogClose = document.querySelector("#sessionsDialogClose");
const persistenceNotice = document.querySelector("#persistenceNotice");
const confirmDialog = document.querySelector("#confirmDialog");
const confirmMessage = document.querySelector("#confirmMessage");
const confirmAccept = document.querySelector("#confirmAccept");
const confirmCancel = document.querySelector("#confirmCancel");
const storageStatement = document.querySelector("#storageStatement");
const sidebarToggle = document.querySelector("#sidebarToggle");
const settingsOpenButtons = document.querySelectorAll("#settingsOpenDesktop, #settingsOpenMobile");
const settingsDialog = document.querySelector("#settingsDialog");
const agentSettingsPanel = document.querySelector("#agentSettings");
const agentRetention = document.querySelector("#agentRetention");
const agentAutoCompact = document.querySelector("#agentAutoCompact");
const agentRelease = document.querySelector("#agentRelease");
const settingsClose = document.querySelector("#settingsClose");
const appearanceSelect = document.querySelector("#appearanceSelect");
const generationTemperature = document.querySelector("#generationTemperature");
const generationTopP = document.querySelector("#generationTopP");
const generationTopK = document.querySelector("#generationTopK");
const generationSeed = document.querySelector("#generationSeed");
const generationMaxTokens = document.querySelector("#generationMaxTokens");
const generationEffective = document.querySelector("#generationEffective");
const generationReset = document.querySelector("#generationReset");
const clearSessionsButton = document.querySelector("#clearSessions");
const sessionMenu = document.querySelector("#sessionActionMenu");
const sessionRenameButton = document.querySelector("#sessionRenameAction");
const sessionDownloadWorkspaceButton = document.querySelector("#sessionDownloadWorkspaceAction");
const sessionDownloadHistoryButton = document.querySelector("#sessionDownloadHistoryAction");
const sessionDeleteButton = document.querySelector("#sessionDeleteAction");
const sessionActionRenameLabel = "Rename";
const sessionActionDeleteLabel = "Delete";
const sidebarTitle = document.querySelector("#sidebar h2");
const storageHooks = window.__vulformerStorage || {};
const openDbDelegate = storageHooks.openDB || openDB;
const memoryAttachments = new Map();

let activeSessionId = null;
const sessions = new Map();
let db = null;
let initializationActive = true;
let requestActive = false;
let sendPreflightActive = false;
let sendPreflightToken = 0;
let codingFileImportActive = false;
let activeRequestController = null;
let activeCodingRun = null;
let stopRequested = false;
let storageUnavailable = false;
let storageFailureNotified = false;

class StorageUpgradeBlockedError extends Error {}
let sessionsDialogFocusReturn = null;
let searchDialogFocusReturn = null;
let confirmFocusReturn = null;
let pendingConfirmation = null;
let activeMenuSessionId = null;
let menuAnchor = null;
let renameSessionId = null;
let renameSessionLocation = "desktop";
let renameSessionDraft = "";
let sidebarCollapsed = false;
let localStorageAvailable = false;
let settingsOpenButton = null;
let appearance = "system";
let pendingSettingsClose = false;
let menuDismissBoundaries = [];
let currentModelInfo = null;
let modelInfoReady = false;
let chatInitialized = false;
let startupModelInfoDiagnostic = null;

function nowStamp() {
  return Date.now();
}

function normalizeTitleText(value) {
  return String(value ?? "")
    .replace(/\r\n?/g, "\n")
    .replace(/\s+/g, " ")
    .trim();
}

function boundedTitle(value) {
  const normalized = normalizeTitleText(value);
  if (!normalized) return "";
  if (normalized.length <= CHAT_TITLE_MAX) return normalized;
  return `${normalized.slice(0, CHAT_TITLE_MAX - 1).trim()}…`;
}

function deriveTitleFromFirstPrompt(promptText, attachments) {
  const titleFromText = boundedTitle(promptText);
  if (titleFromText) return titleFromText;
  if ((attachments || []).length > 0) return ATTACHMENT_FALLBACK_TITLE;
  return NEW_CHAT_TITLE;
}

function hasUserContent(text, attachments) {
  return text.trim().length > 0 || (attachments?.length ?? 0) > 0;
}

function isSupportedImage(file) {
  return file?.type === "image/png" || file?.type === "image/jpeg";
}

function makeSession(isPersisted = false, modelInfo = currentModelInfo) {
  const timestamp = nowStamp();
  return {
    id: newLocalId(),
    title: NEW_CHAT_TITLE,
    createdAt: timestamp,
    updatedAt: timestamp,
    schemaVersion: SCHEMA_VERSION,
    modelKey: modelInfo?.modelKey ?? null,
    conversationKey: modelInfo?.conversationKey,
    modelDisplayName: modelInfo?.modelDisplayName ?? null,
    messages: [],
    responseId: null,
    responseMessageCount: 0,
    isPersisted,
    titleIsDerived: false,
    draftPrompt: "",
    draftFiles: []
  };
}

function createDraftFile(file) {
  return {
    id: newLocalId(),
    file,
    name: file?.name ?? "",
    type: file?.type || "application/octet-stream",
    size: file?.size ?? 0
  };
}

function completedMessages(session) {
  return session.messages.filter(
    (message) =>
      !message?.streaming && !message?.codingTrace &&
      (message?.role === "user" || message?.role === "assistant")
  );
}

function textMessages(session) {
  return completedMessages(session).filter(message => !message.generationMode);
}

function selectedGenerationMode() {
  return currentModelInfo?.generationModes?.find(mode => mode.id === generationMode.value);
}

function updateGenerationModeControl(disabled) {
  const modes = currentModelInfo?.generationModes || [];
  generationModeControl.hidden = modes.length === 0;
  openTranslateView.hidden = currentModelInfo?.textGeneration === false;
  const entries = currentModelInfo?.textGeneration === false
    ? modes : [{ id: "chat", label: "Chat" }, ...modes];
  const selected = generationMode.value;
  generationMode.replaceChildren(...entries.map(mode => new Option(mode.label, mode.id)));
  if (entries.some(mode => mode.id === selected)) generationMode.value = selected;
  generationMode.disabled = disabled || entries.length === 1;
}

function hasCompletedHistory(session) {
  return Boolean(session && completedMessages(session).length > 0);
}

function isCodingSession(session) {
  return currentModelInfo?.codingAgent && isCurrentModelSession(session);
}

function hasDownloadableHistory(session) {
  return isCodingSession(session) ? session.messages.length > 0 : hasCompletedHistory(session);
}

function hasWorkspaceFiles(session) {
  return Boolean(currentModelInfo?.codingAgent && session?.codingWorkspace?.fileCount);
}

function canDownloadSession(session) {
  return hasWorkspaceFiles(session) || hasDownloadableHistory(session);
}

function historicalAttachments(session) {
  return textMessages(session).flatMap((message) => message.attachments || []);
}

function appendInlineDiagnostic(session, message, role = "error") {
  session.messages.push({
    id: newLocalId(),
    role,
    content: String(message),
    createdAt: nowStamp(),
    attachments: []
  });
  renderConversation(session);
}

function generationOptions() {
  const options = {};
  const number = (element, name, valid) => {
    if (!element || element.value.trim() === "") return;
    const value = Number(element.value);
    if (!Number.isFinite(value) || !valid(value)) {
      throw new Error(`${name} is out of range.`);
    }
    options[name] = value;
  };
  number(generationTemperature, "temperature", (value) => value >= 0 && value <= 2);
  number(generationTopP, "top_p", (value) => value > 0 && value <= 1);
  if (!currentModelInfo?.codingAgent) {
    number(generationTopK, "vulformer_top_k", (value) =>
      Number.isSafeInteger(value) && value >= 0 && value <= 2147483647);
  }
  number(generationSeed, "vulformer_seed", (value) =>
    Number.isSafeInteger(value) && value >= 0);
  number(generationMaxTokens, "max_output_tokens", (value) =>
    Number.isSafeInteger(value) && value > 0);
  return options;
}

function buildResponsesRequest(session, controls) {
  const messages = textMessages(session).map(({ role, content }) => ({ role, content }));
  const previous = session.responseId &&
    session.responseMessageCount <= messages.length ? session.responseId : null;
  const added = previous ? messages.slice(session.responseMessageCount) : messages;
  return {
    model: session.modelKey,
    input: added.length === 1 && added[0].role === "user" ? added[0].content : added,
    ...(previous ? { previous_response_id: previous } : {}),
    stream: true,
    ...controls
  };
}

function attachmentDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("An attached image could not be read."));
    reader.readAsDataURL(blob);
  });
}

async function buildImageRequest(session, controls, newImageRecords) {
  const input = [];
  let attachmentBytes = 0;
  for (const message of textMessages(session)) {
    const attachments = message.attachments || [];
    if (attachments.length === 0) {
      input.push({ role: message.role, content: message.content });
      continue;
    }
    const parts = [];
    for (const reference of attachments) {
      const record = newImageRecords.find((image) => image.id === reference.id) ||
        await loadAttachmentRecord(reference.id);
      if (!isSupportedImage(record?.blob)) {
        throw new Error("Every image in this conversation must be an available PNG or JPEG file.");
      }
      attachmentBytes += record.blob.size;
      if (attachmentBytes > Math.floor(CONVERSATION_BYTES_LIMIT * 3 / 4)) {
        throw new Error("The attached images exceed the chat request size limit.");
      }
      const url = await attachmentDataUrl(record.blob);
      parts.push({ type: "input_image", image_url: url });
    }
    if (message.content.trim().length > 0) {
      parts.push({ type: "input_text", text: message.content });
    }
    input.push({ role: message.role, content: parts });
  }
  return { model: session.modelKey, input, stream: true, ...controls };
}

function activeSession() {
  return sessions.get(activeSessionId) || null;
}

function isLegacySession(session) {
  return typeof session?.modelKey !== "string";
}

function isCurrentModelSession(session) {
  return Boolean(currentModelInfo && session?.modelKey === currentModelInfo.modelKey &&
    (!session.conversationKey || session.conversationKey === currentModelInfo.conversationKey));
}

function visibleSessions() {
  return [...sessions.values()].filter(
    (session) =>
      isCurrentModelSession(session) &&
      (hasCompletedHistory(session) || session.codingWorkspace?.fileCount ||
        session.isPersisted || session.id === activeSessionId)
  );
}

function legacySessions() {
  return [...sessions.values()]
    .filter(session => isLegacySession(session) ||
      (session.conversationKey && !isCurrentModelSession(session) &&
        (session.isPersisted || hasDownloadableHistory(session) || session.draftPrompt)))
    .sort((left, right) => (right.updatedAt ?? 0) - (left.updatedAt ?? 0));
}

function orderedSessions() {
  return visibleSessions().sort((left, right) => (right.updatedAt ?? 0) - (left.updatedAt ?? 0));
}

function safeLower(value) {
  return String(value ?? "").toLocaleLowerCase();
}

function buildSearchExcerpt(content, query) {
  const normalized = String(content ?? "");
  const normalizedLower = safeLower(normalized);
  const queryLower = safeLower(query);
  const index = normalizedLower.indexOf(queryLower);
  if (index < 0) return "";

  const start = Math.max(0, index - Math.floor(SEARCH_RESULT_EXCERPT_LIMIT / 2));
  const end = Math.min(
    normalized.length,
    index + queryLower.length + Math.floor(SEARCH_RESULT_EXCERPT_LIMIT / 2)
  );
  const snippet = normalized.slice(start, end);
  const prefix = start > 0 ? "…" : "";
  const suffix = end < normalized.length ? "…" : "";
  return `${prefix}${snippet}${suffix}`.trim();
}

function searchSessions(query) {
  const normalizedQuery = String(query ?? "").trim();
  const matchesQuery = safeLower(normalizedQuery);

  if (!matchesQuery) {
    return [];
  }

  const rows = orderedSessions().filter(isCurrentModelSession);
  const results = [];

  for (const session of rows) {
    const title = fullSessionTitle(session);
    if (safeLower(title).includes(matchesQuery)) {
      results.push({
        sessionId: session.id,
        title,
        excerpt: ""
      });
      continue;
    }

    for (const message of session.messages) {
      if (message?.streaming || message?.role !== "user" && message?.role !== "assistant") {
        continue;
      }
      const content = String(message.content ?? "");
      if (!safeLower(content).includes(matchesQuery)) {
        continue;
      }

      results.push({
        sessionId: session.id,
        title,
        excerpt: buildSearchExcerpt(content, normalizedQuery)
      });
      break;
    }
  }

  return results;
}

function fullSessionTitle(session) {
  return session.title || NEW_CHAT_TITLE;
}

function messageLabel(message) {
  return message.role === "compaction" ? "Compaction" : message.label;
}

function messageStatusText(message) {
  if (message.finishReason === "cancelled") return "Stopped.";
  if (message.finishReason === "length") return "Reached token limit.";
  return "";
}

function messageAttachmentText(message) {
  return `Attachments: ${message.attachments.map(attachment => attachment.name).join(", ")}`;
}

// Code exports the selected session's complete display transcript, including
// collapsed entries and interrupted output that are omitted from saved context.
function sessionHistoryBlob(session) {
  const messages = isCodingSession(session)
    ? session.messages : session.messages.map(asStoredMessage).filter(Boolean);
  const roles = { user: "User", assistant: "Assistant" };
  const parts = [fullSessionTitle(session), "\n"];
  for (const message of messages) {
    const label = messageLabel(message) || roles[message.role];
    parts.push("\n");
    if (label) parts.push(label, ":\n");
    parts.push(message.content, "\n");
    const status = messageStatusText(message);
    if (status) parts.push(status, "\n");
    if (message.attachments?.length) parts.push(messageAttachmentText(message), "\n");
  }
  return new Blob(parts, { type: "text/plain;charset=utf-8" });
}

function sessionDownload(session, format = hasWorkspaceFiles(session) ? "workspace" : "history") {
  const stem = fullSessionTitle(session)
    .replace(/[<>:"/\\|?*\u0000-\u001f\u007f]/g, "_")
    .replace(/[. ]+$/g, "")
    .slice(0, 80) || "chat";
  if (format === "workspace") {
    return { blob: session.codingWorkspace.archive(), filename: `vulformer-workspace-${stem}.zip` };
  }
  return { blob: sessionHistoryBlob(session), filename: `vulformer-chat-${stem}.txt` };
}

function clearSearchResultsState() {
  if (searchStatus) {
    searchStatus.textContent = SEARCH_INITIAL_STATUS;
  }
  if (searchResultsList) {
    searchResultsList.replaceChildren();
  }
}

function renderSearchResults(query) {
  if (!searchResultsList || !searchStatus) return;

  const matches = searchSessions(query);

  searchResultsList.replaceChildren();

  if (!query?.trim()) {
    searchStatus.textContent = SEARCH_INITIAL_STATUS;
    return;
  }

  if (matches.length === 0) {
    searchStatus.textContent = SEARCH_NO_MATCHES_STATUS;
    return;
  }

  for (const match of matches) {
    const item = document.createElement("li");

    const button = document.createElement("button");
    button.type = "button";
    button.className = "session-search-result";
    button.dataset.sessionId = match.sessionId;

    const title = document.createElement("span");
    title.className = "session-search-title";
    title.textContent = match.title;
    button.appendChild(title);

    if (match.excerpt) {
      const excerpt = document.createElement("p");
      excerpt.className = "session-search-excerpt";
      excerpt.textContent = match.excerpt;
      button.appendChild(excerpt);
    }

    item.appendChild(button);
    searchResultsList.append(item);
  }

  searchStatus.textContent = `${matches.length} session${matches.length === 1 ? "" : "s"} match${matches.length === 1 ? "" : "es"} for ${query.trim()}`;
}

function openSearchDialog(event) {
  if (shouldDisableControl() || !searchDialog || !searchInput) return;

  searchDialogFocusReturn = null;
  if (sessionsDialog.open && event?.currentTarget === sessionsDialog.querySelector("#searchSessionsMobile")) {
    searchDialogFocusReturn = sessionsToggle;
  } else {
    searchDialogFocusReturn = event?.currentTarget || document.activeElement;
  }

  if (sessionsDialog.open) {
    closeSessionsDialog();
  }

  searchInput.value = "";
  clearSearchResultsState();
  searchDialog.showModal();
  queueMicrotask(() => {
    searchInput.focus();
  });
}

function closeSearchDialog() {
  if (!searchDialog?.open) return;
  searchDialog.close();
  if (searchDialogFocusReturn && typeof searchDialogFocusReturn.focus === "function") {
    searchDialogFocusReturn.focus();
  }
  searchDialogFocusReturn = null;
}

function setPersistenceNotice() {
  if (storageFailureNotified) return;
  storageFailureNotified = true;
  persistenceNotice.textContent =
    "Local session storage is unavailable in this context; this conversation stays local to this tab only.";
}

function clearPersistenceNotice() {
  persistenceNotice.textContent = "";
}

function notifyStorageFailure() {
  storageUnavailable = true;
  setPersistenceNotice();
}

function notifyStorageUpgradeBlocked() {
  storageUnavailable = true;
  storageFailureNotified = true;
  persistenceNotice.textContent =
    "Local session storage upgrade is blocked by another tab. Close other Vulformer Chat tabs to restore persistence; this conversation stays local to this tab only.";
}

function notifySessionLimit() {
  storageFailureNotified = true;
  persistenceNotice.textContent =
    `This browser keeps at most ${LOCAL_SESSION_LIMIT} local sessions; delete history before saving another.`;
}

function withStorageSupport() {
  return !storageUnavailable;
}

function isTextContent(value) {
  return String(value ?? "");
}

function renderRuntimeDiagnostic(message) {
  const row = document.createElement("div");
  row.className = "message error runtime-diagnostic";
  const content = document.createElement("span");
  content.className = "message-content";
  content.textContent = String(message);
  row.append(content);
  chat.replaceChildren(row);
}

function setControlDisabled(disabled) {
  const selectors = [
    ...searchButtons,
    searchCloseButton,
    newChatButton,
    newChatMobileButton,
    promptInput,
    clearSessionsButton,
    ...[...sessionList.querySelectorAll(".session-title-button, .session-menu-button")],
    ...[...sessionListMobile.querySelectorAll(".session-title-button, .session-menu-button")],
    ...[...legacySessionList.querySelectorAll(".session-title-button, .session-menu-button")],
    ...[...legacySessionListMobile.querySelectorAll(".session-title-button, .session-menu-button")],
    ...chat.querySelectorAll(".message-regenerate"),
    ...sessionMenu.querySelectorAll("button"),
    ...(searchResultsList ? [...searchResultsList.querySelectorAll("button")] : [])
  ];

  for (const control of selectors) {
    if (control) {
      control.disabled = disabled;
    }
  }
  for (const control of [sessionsToggle, sidebarToggle, ...settingsOpenButtons]) {
    if (control) control.disabled = initializationActive;
  }
  updateSessionDownloadButtons(disabled);
  updateCompactHistoryButtons(disabled);
  const generationActive = requestActive && !sendPreflightActive;
  updateGenerationModeControl(disabled);
  const selected = selectedGenerationMode();
  promptInput.readOnly = selected?.textInput === false;
  if (generationActive) {
    promptInput.placeholder = "Generating…";
  } else if (selected) {
    const hint = selected.textInputHint || "Enter a prompt";
    promptInput.placeholder = selected.textInput
      ? (selected.imageInput ? `${hint} or drop a PNG/JPEG image` : hint)
      : "Drop a PNG/JPEG image";
  } else if (currentModelInfo?.codingAgent) {
    promptInput.placeholder = 'Enter prompt or drop files (e.g. Create a page that shows "Hello World")';
  } else {
    promptInput.placeholder = currentModelInfo?.imageInput
      ? "Enter prompt or drop PNG/JPEG images" : "Enter prompt";
  }
  sendButton.disabled = initializationActive || sendPreflightActive || codingFileImportActive ||
    (!requestActive && activeSession()?.conversationKey && !isCurrentModelSession(activeSession()));
  sendButton.textContent = generationActive ? "Stop" : "Send";
  sendButton.setAttribute("aria-label", generationActive ? "Stop" : "Send");
  updateCodingInputControl();
  codingExecution?.publishDownloadAvailability();
  if (!disabled && refreshPending) void refreshCurrentModel();
}

function updateCodingInputControl() {
  const available = Boolean(activeCodingRun && !stopRequested && activeCodingRun.session === activeSession());
  addCodingInputButton.hidden = !available;
  addCodingInputButton.disabled = !available || activeCodingRun.sending || !promptInput.value.trim();
  if (available) {
    promptInput.disabled = false;
    promptInput.placeholder = "Add input to this run";
  } else if (requestActive) {
    promptInput.disabled = true;
    promptInput.placeholder = "Generating…";
  }
}

function shouldDisableControl() {
  return initializationActive || requestActive || sendPreflightActive || codingFileImportActive;
}

function hasCompactableHistory(session) {
  return hasCompletedHistory(session) && historicalAttachments(session).length === 0;
}

function updateCompactHistoryButtons(disabled) {
  const session = activeSession();
  const hidden = !isCodingSession(session);
  const unavailable = disabled || hidden || !hasCompactableHistory(session);
  for (const button of compactHistoryButtons) {
    button.hidden = hidden;
    button.disabled = unavailable;
  }
}

function beginSendPreflight() {
  sendPreflightActive = true;
  const token = ++sendPreflightToken;
  setControlDisabled(true);
  return token;
}

function finishSendPreflight(token) {
  if (token !== sendPreflightToken) return;
  sendPreflightActive = false;
  setControlDisabled(shouldDisableControl());
}

function ensureStorageAvailable() {
  if (localStorageAvailable) {
    return true;
  }
  try {
    localStorage.setItem("vulformer.localStorageProbe", "1");
    localStorage.removeItem("vulformer.localStorageProbe");
    localStorageAvailable = true;
    return true;
  } catch {
    localStorageAvailable = false;
    return false;
  }
}

function readStorageMode() {
  if (!ensureStorageAvailable()) return "system";
  try {
    const stored = localStorage.getItem(STORAGE_KEYS.appearance);
    if (THEME_OPTIONS.includes(stored)) return stored;
    return "system";
  } catch {
    return "system";
  }
}

function writeStorageMode(value) {
  if (!THEME_OPTIONS.includes(value)) return;
  if (!ensureStorageAvailable()) return;
  try {
    localStorage.setItem(STORAGE_KEYS.appearance, value);
  } catch {
    localStorageAvailable = false;
  }
}

function getSystemTheme() {
  if (!window.matchMedia) return "light";
  return window.matchMedia(SYSTEM_THEME_QUERY).matches ? "dark" : "light";
}

function readSidebarPreference() {
  if (!ensureStorageAvailable()) return false;
  try {
    return localStorage.getItem(STORAGE_KEYS.sidebarCollapsed) === "1";
  } catch {
    return false;
  }
}

function writeSidebarPreference(value) {
  if (!ensureStorageAvailable()) return;
  try {
    if (value) {
      localStorage.setItem(STORAGE_KEYS.sidebarCollapsed, "1");
    } else {
      localStorage.removeItem(STORAGE_KEYS.sidebarCollapsed);
    }
  } catch {
    localStorageAvailable = false;
  }
}

function applyTheme() {
  const root = document.documentElement;
  if (appearance === "light") {
    root.setAttribute("data-theme", "light");
    root.removeAttribute("data-system-theme");
    return;
  }
  if (appearance === "dark") {
    root.setAttribute("data-theme", "dark");
    root.removeAttribute("data-system-theme");
    return;
  }
  root.setAttribute("data-theme", "system");
  root.setAttribute("data-system-theme", getSystemTheme());
}

function handleSystemTheme() {
  if (appearance !== "system") return;
  applyTheme();
}

function setAppearance(value) {
  if (!THEME_OPTIONS.includes(value)) {
    value = "system";
  }
  appearance = value;
  appearanceSelect.value = appearance;
  applyTheme();
  writeStorageMode(appearance);
}

function updateSidebarButtons() {
  const desktopSearchButton = searchButtons[0];
  if (desktopSearchButton) {
    desktopSearchButton.setAttribute("aria-label", "Search sessions");
    desktopSearchButton.title = "Search sessions";
    const searchLabel = desktopSearchButton.querySelector(".button-label");
    if (searchLabel) {
      searchLabel.hidden = true;
    }
  }

  newChatButton.setAttribute("aria-label", "New chat");
  newChatButton.title = "New chat";
  const newChatLabel = newChatButton.querySelector(".button-label");
  if (newChatLabel) {
    newChatLabel.hidden = true;
  }

  for (const toggle of [sidebarToggle]) {
    const closeIcon = toggle.querySelector("[data-icon-key='panelLeftClose']");
    const openIcon = toggle.querySelector("[data-icon-key='panelLeftOpen']");
    if (closeIcon) {
      closeIcon.hidden = sidebarCollapsed;
    }
    if (openIcon) {
      openIcon.hidden = !sidebarCollapsed;
    }
  }
  const toggleLabel = sidebarToggle.querySelector(".button-label");
  if (toggleLabel) {
    toggleLabel.hidden = true;
  }
  sidebarToggle.setAttribute("aria-label", sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar");
  sidebarToggle.title = sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar";
}

function applySidebarState(nextCollapsed) {
  sidebarCollapsed = Boolean(nextCollapsed);
  sidebar.dataset.collapsed = sidebarCollapsed ? "true" : "false";
  sidebar.setAttribute("aria-expanded", sidebarCollapsed ? "false" : "true");
  sidebarToggle.setAttribute("aria-expanded", sidebarCollapsed ? "false" : "true");
  updateSidebarButtons();
  writeSidebarPreference(sidebarCollapsed);
}

async function createOrOpenDatabase() {
  if (db) return db;
  if (!withStorageSupport()) return null;
  try {
    if (!window.indexedDB) {
      throw new Error("indexedDB is unavailable in this browser.");
    }
    if (!db) {
      let abandoned = false;
      let openedDatabase = null;
      let rejectBlocked;
      const blocked = new Promise((_resolve, reject) => {
        rejectBlocked = reject;
      });
      const opening = openDbDelegate(DB_NAME, DB_VERSION, {
        upgrade(database, oldVersion, _newVersion, transaction) {
          let sessions;
          if (oldVersion < 1 && !database.objectStoreNames.contains(STORE_NAME)) {
            sessions = database.createObjectStore(STORE_NAME, { keyPath: "id" });
          } else {
            sessions = transaction.objectStore(STORE_NAME);
          }
          if (
            oldVersion < 2 &&
            !database.objectStoreNames.contains(ATTACHMENT_STORE_NAME)
          ) {
            const attachments = database.createObjectStore(ATTACHMENT_STORE_NAME, {
              keyPath: "id"
            });
            attachments.createIndex(ATTACHMENT_SESSION_INDEX, "sessionId");
          }
          if (
            oldVersion < 3 &&
            !sessions.indexNames.contains(SESSION_UPDATED_AT_INDEX)
          ) {
            sessions.createIndex(SESSION_UPDATED_AT_INDEX, "updatedAt");
          }
        },
        blocked() {
          if (abandoned) return;
          abandoned = true;
          rejectBlocked(new StorageUpgradeBlockedError());
        },
        blocking() {
          openedDatabase?.close();
          if (db === openedDatabase) db = null;
        }
      });
      const trackedOpening = opening.then((database) => {
        openedDatabase = database;
        if (abandoned) database.close();
        return database;
      });
      trackedOpening.catch(() => {});
      db = await Promise.race([trackedOpening, blocked]);
    }
    return db;
  } catch (error) {
    if (error instanceof StorageUpgradeBlockedError) {
      notifyStorageUpgradeBlocked();
    } else {
      notifyStorageFailure();
    }
    return null;
  }
}

function asStoredAttachment(attachment) {
  return {
    id: attachment.id || newLocalId(),
    messageId: String(attachment.messageId || ""),
    name: String(attachment.name || ""),
    type: String(attachment.type || "application/octet-stream"),
    size: Number.isFinite(attachment.size) ? attachment.size : 0,
    sha256: String(attachment.sha256 || "")
  };
}

function asStoredMessage(message) {
  if (message?.streaming || message?.codingTrace) {
    return null;
  }
  if (message?.role !== "user" && message?.role !== "assistant" && message?.role !== "compaction") {
    return null;
  }
  return {
    id: String(message.id || newLocalId()),
    ...(message.generationMode ? { generationMode: message.generationMode } : {}),
    role: message.role,
    content: `${message.content ?? ""}`,
    createdAt: Number(message.createdAt ?? nowStamp()),
    finishReason:
      message.role === "assistant" &&
      ["stop", "length", "cancelled"].includes(message.finishReason)
        ? message.finishReason
        : null,
    attachments: (message.attachments || []).map((attachment) =>
      asStoredAttachment({ ...attachment, messageId: message.id })
    )
  };
}

function hasExactObjectKeys(value, keys) {
  return (
    value !== null &&
    typeof value === "object" &&
    !Array.isArray(value) &&
    Object.keys(value).length === keys.length &&
    keys.every((key) => Object.hasOwn(value, key))
  );
}

function validStoredAttachmentV3(attachment) {
  return (
    hasExactObjectKeys(
      attachment,
      ["id", "messageId", "name", "type", "size", "sha256"]
    ) &&
    typeof attachment.id === "string" &&
    attachment.id.length > 0 &&
    typeof attachment.messageId === "string" &&
    typeof attachment.name === "string" &&
    typeof attachment.type === "string" &&
    Number.isSafeInteger(attachment.size) &&
    attachment.size >= 0 &&
    typeof attachment.sha256 === "string"
  );
}

function validStoredMessageV3(message) {
  return (
    hasExactObjectKeys(
      message,
      ["id", "role", "content", "createdAt", "finishReason", "attachments",
       ...(message && Object.hasOwn(message, "generationMode") ? ["generationMode"] : [])]
    ) &&
    (!Object.hasOwn(message, "generationMode") ||
      (typeof message.generationMode === "string" && message.generationMode.length > 0 &&
       message.role !== "compaction")) &&
    typeof message.id === "string" &&
    message.id.length > 0 &&
    ["user", "assistant", "compaction"].includes(message.role) &&
    typeof message.content === "string" &&
    Number.isSafeInteger(message.createdAt) &&
    message.createdAt >= 0 &&
    (message.finishReason === null ||
      (message.role === "assistant" &&
        ["stop", "length", "cancelled"].includes(message.finishReason))) &&
    Array.isArray(message.attachments) &&
    message.attachments.every(validStoredAttachmentV3) &&
    (message.role !== "user" || hasUserContent(message.content, message.attachments)) &&
    (message.role !== "compaction" || (message.content.length > 0 && !message.attachments.length))
  );
}

function validStoredSessionV3(record) {
  return (
    hasExactObjectKeys(
      record,
      [
        "id",
        "title",
        "createdAt",
        "updatedAt",
        "schemaVersion",
        "modelKey",
        ...(Object.hasOwn(record, "conversationKey") ? ["conversationKey"] : []),
        "modelDisplayName",
        "titleIsDerived",
        "messages"
      ]
    ) &&
    (!Object.hasOwn(record, "conversationKey") ||
      (typeof record.conversationKey === "string" && /^[a-f0-9]{64}$/.test(record.conversationKey))) &&
    record.schemaVersion === SCHEMA_VERSION &&
    typeof record.id === "string" &&
    record.id.length > 0 &&
    typeof record.title === "string" &&
    Number.isSafeInteger(record.createdAt) &&
    record.createdAt >= 0 &&
    Number.isSafeInteger(record.updatedAt) &&
    record.updatedAt >= record.createdAt &&
    typeof record.modelKey === "string" &&
    record.modelKey.trim().length > 0 &&
    utf8Bytes(record.modelKey) <= MODEL_KEY_BYTES_LIMIT &&
    typeof record.modelDisplayName === "string" &&
    record.modelDisplayName.trim().length > 0 &&
    utf8Bytes(record.modelDisplayName) <= MODEL_DISPLAY_NAME_BYTES_LIMIT &&
    typeof record.titleIsDerived === "boolean" &&
    Array.isArray(record.messages) &&
    record.messages.every(validStoredMessageV3)
  );
}

function asSessionFromRecord(record) {
  if (!record || typeof record.id !== "string") {
    return null;
  }

  try {
    if (utf8Bytes(JSON.stringify(record)) > CONVERSATION_BYTES_LIMIT) return null;
  } catch {
    return null;
  }

  const recordSchema = Number(record.schemaVersion);
  const isVersionThree = recordSchema === SCHEMA_VERSION;
  if (recordSchema >= SCHEMA_VERSION && !validStoredSessionV3(record)) {
    return null;
  }

  const session = {
    id: record.id,
    title: `${record.title || NEW_CHAT_TITLE}`,
    createdAt: Number(record.createdAt ?? nowStamp()),
    updatedAt: Number(record.updatedAt ?? nowStamp()),
    schemaVersion: Number.isFinite(recordSchema) ? recordSchema : 1,
    modelKey:
      isVersionThree
        ? record.modelKey
        : null,
    conversationKey: isVersionThree ? record.conversationKey : undefined,
    modelDisplayName:
      isVersionThree
        ? record.modelDisplayName
        : null,
    messages: Array.isArray(record.messages)
      ? record.messages
          .filter((message) => message && ["user", "assistant", "compaction"].includes(message.role))
          .map((message) => ({
            id: String(message.id || newLocalId()),
            generationMode: message.generationMode,
            role: message.role,
            content: `${message.content ?? ""}`,
            createdAt: Number(message.createdAt ?? nowStamp()),
            finishReason:
              message.role === "assistant" &&
              ["stop", "length", "cancelled"].includes(message.finishReason)
                ? message.finishReason
                : null,
            attachments: Array.isArray(message.attachments)
              ? message.attachments.map((attachment) => ({
                  id: String(attachment.id || newLocalId()),
                  messageId: String(attachment.messageId || message.id || ""),
                  name: String(attachment.name || ""),
                  type: String(attachment.type || "application/octet-stream"),
                  size: Number.isFinite(attachment.size) ? attachment.size : 0,
                  sha256: String(attachment.sha256 || "")
                }))
              : []
          }))
      : [],
    // A process restart or page reload cannot prove that the server still
    // owns a prior response ID. The next explicit Send reconstructs from the
    // completed local messages instead of guessing at server history.
    responseId: null,
    responseMessageCount: 0,
    isPersisted: true,
    titleIsDerived: Boolean(record.titleIsDerived),
    draftPrompt: "",
    draftFiles: []
  };
  return session;
}

function sessionRecordForStorage(session) {
  return {
    id: session.id,
    title: session.title,
    createdAt: session.createdAt,
    updatedAt: session.updatedAt,
    schemaVersion: SCHEMA_VERSION,
    modelKey: session.modelKey,
    ...(session.conversationKey ? { conversationKey: session.conversationKey } : {}),
    modelDisplayName: session.modelDisplayName,
    titleIsDerived: session.titleIsDerived,
    messages: session.messages.map(asStoredMessage).filter(Boolean)
  };
}

async function loadSavedSessions() {
  const database = await createOrOpenDatabase();
  if (!database) return [];
  try {
    const restored = [];
    let restoredBytes = 0;
    let visited = 0;
    let limited = (await database.count(STORE_NAME)) > LOCAL_SESSION_LIMIT;
    const transaction = database.transaction(STORE_NAME);
    let cursor = await transaction.store
      .index(SESSION_UPDATED_AT_INDEX)
      .openCursor(null, "prev");
    while (cursor && visited < LOCAL_SESSION_LIMIT) {
      ++visited;
      let serializedBytes = 0;
      try {
        serializedBytes = utf8Bytes(JSON.stringify(cursor.value));
      } catch {
        serializedBytes = LOCAL_RESTORE_BYTES_LIMIT + 1;
      }
      if (
        restored.length >= LOCAL_SESSION_LIMIT ||
        serializedBytes > LOCAL_RESTORE_BYTES_LIMIT - restoredBytes
      ) {
        limited = true;
        break;
      }
      restoredBytes += serializedBytes;
      const session = asSessionFromRecord(cursor.value);
      if (session) restored.push(session);
      if (visited === LOCAL_SESSION_LIMIT) break;
      cursor = await cursor.continue();
    }
    restored.sort((left, right) => (right.updatedAt ?? 0) - (left.updatedAt ?? 0));
    if (limited) notifySessionLimit();
    return restored;
  } catch {
    notifyStorageFailure();
    return [];
  }
}

async function persistSession(session, newAttachmentRecords = []) {
  const keepAttachmentsInMemory = () => {
    for (const record of newAttachmentRecords) {
      memoryAttachments.set(record.id, record);
    }
    storageHooks.onMemoryAttachmentChange?.(memoryAttachments.size);
  };
  if (
    !session.isPersisted &&
    [...sessions.values()].filter((candidate) => candidate.isPersisted).length >=
      LOCAL_SESSION_LIMIT
  ) {
    notifySessionLimit();
    keepAttachmentsInMemory();
    return false;
  }
  const database = await createOrOpenDatabase();
  if (!database) {
    keepAttachmentsInMemory();
    session.isPersisted = false;
    return false;
  }

  try {
    if (newAttachmentRecords.length > 0) {
      const transaction = database.transaction(
        [STORE_NAME, ATTACHMENT_STORE_NAME],
        "readwrite"
      );
      await transaction.objectStore(STORE_NAME).put(sessionRecordForStorage(session));
      for (const record of newAttachmentRecords) {
        await transaction.objectStore(ATTACHMENT_STORE_NAME).put(record);
      }
      await transaction.done;
    } else {
      await database.put(STORE_NAME, sessionRecordForStorage(session));
    }
    for (const record of newAttachmentRecords) {
      memoryAttachments.delete(record.id);
    }
    storageHooks.onMemoryAttachmentChange?.(memoryAttachments.size);
    session.isPersisted = true;
    return true;
  } catch {
    keepAttachmentsInMemory();
    notifyStorageFailure();
    session.isPersisted = false;
    return false;
  }
}

async function loadAttachmentRecord(attachmentId) {
  if (memoryAttachments.has(attachmentId)) {
    return memoryAttachments.get(attachmentId);
  }
  const database = await createOrOpenDatabase();
  if (!database) return null;
  try {
    return (await database.get(ATTACHMENT_STORE_NAME, attachmentId)) || null;
  } catch {
    notifyStorageFailure();
    return null;
  }
}

async function removeFromStorage(sessionId) {
  for (const [id, attachment] of memoryAttachments) {
    if (attachment.sessionId === sessionId) {
      memoryAttachments.delete(id);
    }
  }
  const database = await createOrOpenDatabase();
  if (!database) return false;
  try {
    const transaction = database.transaction(
      [STORE_NAME, ATTACHMENT_STORE_NAME],
      "readwrite"
    );
    const attachmentStore = transaction.objectStore(ATTACHMENT_STORE_NAME);
    const attachmentIds = await attachmentStore
      .index(ATTACHMENT_SESSION_INDEX)
      .getAllKeys(sessionId);
    for (const attachmentId of attachmentIds) {
      await attachmentStore.delete(attachmentId);
    }
    await transaction.objectStore(STORE_NAME).delete(sessionId);
    await transaction.done;
    return true;
  } catch {
    notifyStorageFailure();
    return false;
  }
}

async function clearStorageSessions() {
  memoryAttachments.clear();
  const database = await createOrOpenDatabase();
  if (!database) return false;
  try {
    const transaction = database.transaction(
      [STORE_NAME, ATTACHMENT_STORE_NAME],
      "readwrite"
    );
    await transaction.objectStore(STORE_NAME).clear();
    await transaction.objectStore(ATTACHMENT_STORE_NAME).clear();
    await transaction.done;
    return true;
  } catch {
    notifyStorageFailure();
    return false;
  }
}

function positionSessionMenu(button) {
  if (!button || sessionMenu.hidden) return;
  const buttonRect = button.getBoundingClientRect();
  const menuRect = sessionMenu.getBoundingClientRect();

  const left = Math.max(
    8,
    Math.min(
      buttonRect.right - menuRect.width,
      window.innerWidth - menuRect.width - 8
    )
  );
  let top = buttonRect.bottom + 6;
  if (top + menuRect.height > window.innerHeight - 8) {
    top = buttonRect.top - menuRect.height - 6;
  }
  top = Math.max(8, Math.min(top, window.innerHeight - menuRect.height - 8));

  sessionMenu.style.left = `${Math.round(left)}px`;
  sessionMenu.style.top = `${Math.round(top)}px`;
}

function closeSessionMenu({ focusAnchor = false } = {}) {
  if (!activeMenuSessionId) return;
  sessionMenu.hidden = true;
  sessionMenu.setAttribute("aria-hidden", "true");
  if (menuAnchor) {
    menuAnchor.setAttribute("aria-expanded", "false");
  }
  activeMenuSessionId = null;
  if (focusAnchor && menuAnchor) {
    menuAnchor.focus();
  }
  menuAnchor = null;
  if (sessionMenu.parentElement !== document.body) {
    document.body.append(sessionMenu);
  }
}

function commitMenuDismissListeners() {
  if (menuDismissBoundaries.length > 0) return;
  const pointer = (event) => {
    if (!activeMenuSessionId) return;
    const target = event.target;
    if (!(target instanceof Node)) return;
    if (
      sessionMenu.contains(target) ||
      target instanceof HTMLElement && target.closest(".session-menu-button")
    ) {
      return;
    }
    closeSessionMenu({ focusAnchor: true });
  };

  const keydown = (event) => {
    if (!activeMenuSessionId) return;
    if (event.key === "Escape") {
      event.preventDefault();
      closeSessionMenu({ focusAnchor: true });
      return;
    }

    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const items = [...sessionMenu.querySelectorAll("button:not([hidden]):not(:disabled)")];
      const index = items.findIndex((button) => button === document.activeElement);
      if (index < 0) {
        items[0]?.focus();
        return;
      }
      if (event.key === "ArrowDown") {
        items[(index + 1) % items.length].focus();
      } else {
        items[(index - 1 + items.length) % items.length].focus();
      }
      return;
    }

    const active = document.activeElement;
    if (event.key === "Tab" && sessionMenu.contains(active)) {
      event.preventDefault();
      const items = [...sessionMenu.querySelectorAll("button:not([hidden]):not(:disabled)")];
      const index = items.findIndex((button) => button === active);
      const nextIndex = (index + (event.shiftKey ? -1 : 1) + items.length) % items.length;
      items[nextIndex]?.focus();
    }
  };

  menuDismissBoundaries = [
    { event: "pointerdown", handler: pointer, options: true },
    { event: "keydown", handler: keydown, options: true }
  ];

  for (const item of menuDismissBoundaries) {
    document.addEventListener(item.event, item.handler, item.options);
  }
}

function openSessionMenu(button, sessionId) {
  if (!button || !sessionId || shouldDisableControl()) return;
  if (activeMenuSessionId === sessionId && !sessionMenu.hidden) return;

  closeSessionMenu();
  activeMenuSessionId = sessionId;
  menuAnchor = button;
  menuAnchor.setAttribute("aria-expanded", "true");
  if (button.dataset.location?.includes("mobile")) {
    sessionsDialog.querySelector("form")?.append(sessionMenu);
  } else if (sessionMenu.parentElement !== document.body) {
    document.body.append(sessionMenu);
  }
  sessionMenu.hidden = false;
  sessionMenu.dataset.sessionId = sessionId;
  sessionMenu.setAttribute("aria-hidden", "false");
  sessionMenu.dataset.location = button.dataset.location || "desktop";
  syncIcon(sessionRenameButton, "pencil", true, sessionActionRenameLabel);
  syncIcon(sessionDownloadWorkspaceButton, "download", true, "Download workspace");
  syncIcon(sessionDownloadHistoryButton, "download", true, "Download chat history");
  syncIcon(sessionDeleteButton, "trash2", true, sessionActionDeleteLabel);

  const session = sessions.get(sessionId);
  const legacy = isLegacySession(session);
  sessionRenameButton.hidden = legacy;
  sessionRenameButton.disabled = legacy;
  sessionDownloadWorkspaceButton.hidden = !isCodingSession(session);
  updateSessionDownloadButtons(false);

  sessionRenameButton.dataset.targetSessionId = sessionId;
  sessionDeleteButton.dataset.targetSessionId = sessionId;

  sessionMenu.style.position = "fixed";
  positionSessionMenu(button);
  (legacy ? sessionDeleteButton : sessionRenameButton).focus();
}

function updateSessionDownloadButtons(disabled) {
  const session = sessions.get(activeMenuSessionId);
  sessionDownloadWorkspaceButton.disabled = disabled || !hasWorkspaceFiles(session);
  sessionDownloadHistoryButton.disabled = disabled || !hasDownloadableHistory(session);
}

function reopenRenameInput() {
  if (!renameSessionId) return;
  const location = renameSessionLocation;
  const rootId = location === "mobile" ? "#sessionListMobile" : "#sessionList";
  const row = document.querySelector(`${rootId} li[data-session-id="${CSS.escape(renameSessionId)}"]`);
  const input = row?.querySelector(".session-title-input");
  if (input instanceof HTMLInputElement) {
    input.value = renameSessionDraft;
    input.focus();
    input.select();
  }
}

async function commitRename(sessionId, rawTitle) {
  const session = sessions.get(sessionId);
  if (!session) {
    renameSessionId = null;
    return;
  }
  if (isLegacySession(session)) {
    renameSessionId = null;
    renderSessionList();
    return;
  }

  const nextTitle = boundedTitle(rawTitle);
  if (!nextTitle) {
    cancelRename();
    return;
  }

  const previousTitle = session.title;
  const previousDerived = session.titleIsDerived;

  session.title = nextTitle;
  session.titleIsDerived = true;
  renameSessionId = null;
  renderSessionList();

  const persisted = await persistSession(session);
  if (!persisted) {
    session.title = previousTitle;
    session.titleIsDerived = previousDerived;
    renderSessionList();
  }
}

function cancelRename() {
  renameSessionId = null;
  renderSessionList();
}

function startRename(sessionId, location = "desktop") {
  if (shouldDisableControl()) return;
  const session = sessions.get(sessionId);
  if (!session || isLegacySession(session)) return;

  renameSessionId = sessionId;
  renameSessionLocation = location;
  renameSessionDraft = fullSessionTitle(session);
  closeSessionMenu();
  renderSessionList();
  reopenRenameInput();
}

function createSessionRow(session, options = {}) {
  const location = options.location;
  const row = document.createElement("li");
  row.className = "session-item";
  row.dataset.sessionId = session.id;
  row.dataset.location = location;

  const selectButton = document.createElement("button");
  selectButton.type = "button";
  selectButton.className = "session-title-button";
  selectButton.dataset.sessionId = session.id;
  selectButton.dataset.location = location;
  selectButton.setAttribute("aria-label", `Load session ${fullSessionTitle(session)}`);
  selectButton.setAttribute("aria-current", session.id === activeSessionId ? "true" : "false");
  selectButton.title = fullSessionTitle(session);

  const titleText = fullSessionTitle(session);

  if (renameSessionId === session.id && options.showRenameInput) {
    const rename = document.createElement("input");
    rename.type = "text";
    rename.className = "session-title-input";
    rename.value = titleText;
    rename.maxLength = CHAT_TITLE_MAX;
    rename.setAttribute("aria-label", `Rename ${titleText}`);
    rename.addEventListener("input", () => {
      renameSessionDraft = rename.value;
    });
    rename.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        void commitRename(session.id, rename.value);
      }
      if (event.key === "Escape") {
        event.preventDefault();
        cancelRename();
      }
    });
    rename.addEventListener("blur", () => {
      if (renameSessionId === session.id) {
        void commitRename(session.id, rename.value);
      }
    });
    selectButton.append(rename);
  } else {
    const title = document.createElement("span");
    title.className = "session-title";
    title.textContent = titleText;
    title.title = `Full title: ${titleText}`;
    selectButton.append(title);
    if (!isCurrentModelSession(session)) {
      const legacy = document.createElement("span");
      legacy.className = "session-model-unknown";
      legacy.textContent = session.modelDisplayName || "Model unknown";
      selectButton.append(legacy);
    }
  }

  const menuButton = document.createElement("button");
  menuButton.type = "button";
  menuButton.className = "session-menu-button";
  menuButton.dataset.sessionId = session.id;
  menuButton.dataset.location = location;
  menuButton.setAttribute("aria-label", "Session actions");
  menuButton.setAttribute("aria-haspopup", "menu");
  menuButton.setAttribute("aria-expanded", session.id === activeMenuSessionId ? "true" : "false");
  menuButton.setAttribute("aria-controls", "sessionActionMenu");
  syncIcon(menuButton, "ellipsis", false, "");

  row.append(selectButton, menuButton);
  return row;
}

function renderSessionList() {
  const order = orderedSessions();
  const legacyOrder = legacySessions();
  const desktopRows = document.createDocumentFragment();
  const mobileRows = document.createDocumentFragment();
  const desktopLegacyRows = document.createDocumentFragment();
  const mobileLegacyRows = document.createDocumentFragment();

  for (const session of order) {
    const sessionTitleIsEdited = renameSessionId === session.id && renameSessionLocation === "desktop";
    const sessionTitleIsEditedInMobile = renameSessionId === session.id && renameSessionLocation === "mobile";

    const desktopRow = createSessionRow(session, {
      location: "desktop",
      showRenameInput: sessionTitleIsEdited
    });
    const mobileRow = createSessionRow(session, {
      location: "mobile",
      showRenameInput: sessionTitleIsEditedInMobile
    });

    desktopRows.append(desktopRow);
    mobileRows.append(mobileRow);
  }

  for (const session of legacyOrder) {
    desktopLegacyRows.append(createSessionRow(session, { location: "legacy-desktop" }));
    mobileLegacyRows.append(createSessionRow(session, { location: "legacy-mobile" }));
  }

  sessionList.replaceChildren(desktopRows);
  sessionListMobile.replaceChildren(mobileRows);
  legacySessionList.replaceChildren(desktopLegacyRows);
  legacySessionListMobile.replaceChildren(mobileLegacyRows);
  if (renameSessionId) {
    reopenRenameInput();
  }

  setControlDisabled(shouldDisableControl());
}

function ensureSessionVisible(sessionId) {
  const button = document.querySelector(`.session-title-button[data-session-id="${CSS.escape(sessionId)}"]`);
  if (button) {
    button.scrollIntoView({ block: "nearest" });
  }
}

function applyActiveSession(sessionId) {
  if (shouldDisableControl()) return;
  const next = sessions.get(sessionId);
  if (!next || sessionId === activeSessionId) {
    return;
  }

  const current = activeSession();
  if (current) {
    storeComposerDraft(current);
    releaseSessionHistory(current);
  }

  activeSessionId = sessionId;
  renderConversation(next, { forceBottom: true });
  setComposerDraftFromActive(next);
  renderSessionList();
  ensureSessionVisible(sessionId);
  promptInput.focus();
}

function applySearchSelection(sessionId) {
  if (!sessionId || shouldDisableControl()) return;
  applyActiveSession(sessionId);
  closeSearchDialog();
  promptInput.focus();
}

function reorderSessionsByActivity() {
  renderSessionList();
}

function applyMessage(session, message) {
  session.messages.push(message);
  session.updatedAt = nowStamp();
  reorderSessionsByActivity();
}

function setComposerDraft(session) {
  promptInput.value = session?.draftPrompt || "";
  renderFiles(session);
}

function storeComposerDraft(session) {
  if (!session) return;
  session.draftPrompt = promptInput.value;
}

function renderFiles(session) {
  const fragment = document.createDocumentFragment();
  for (const file of session?.draftFiles ?? []) {
    const item = document.createElement("span");
    item.className = "badge";

    const name = document.createElement("span");
    name.className = "attachment-name";
    name.textContent = file.name;

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "remove";
    remove.textContent = "x";
    remove.setAttribute("aria-label", `Remove ${name.textContent}`);
    remove.addEventListener("click", () => {
      if (shouldDisableControl() || activeSession() !== session) return;
      session.draftFiles = session.draftFiles.filter(entry => entry.id !== file.id);
      setComposerDraft(session);
    });

    item.append(name, remove);
    fragment.append(item);
  }

  filesContainer.hidden = fragment.childElementCount === 0;
  filesContainer.replaceChildren(fragment);
}

function setComposerDraftFromActive(session) {
  if (!session) return;
  setComposerDraft(session);
}

function renderGeneratedImage(attachment) {
  const image = document.createElement("img");
  image.className = "generated-image";
  image.alt = attachment.name;
  void loadAttachmentRecord(attachment.id).then(async record => {
    if (!isSupportedImage(record?.blob)) return;
    const url = await attachmentDataUrl(record.blob);
    if (image.isConnected) image.src = url;
  }).catch(() => { image.alt = "Generated image could not be loaded."; });
  return image;
}

function renderMessage(message, session) {
  const expandable = message.role === "coding-output" || message.role === "compaction";
  const row = document.createElement(expandable ? "details" : "div");
  row.className = `message ${message.role}`;
  row.dataset.messageId = message.id;
  if (message.role === "notice") row.setAttribute("role", "status");

  const labelText = messageLabel(message);
  if (labelText) {
    const label = document.createElement(expandable ? "summary" : "span");
    label.className = "message-label";
    label.textContent = labelText;
    if (expandable) {
      row.open = message.expanded ?? false;
      label.addEventListener("click", () => { message.expanded = !row.open; });
    }
    row.append(label);
  }
  const content = document.createElement(message.role === "coding-output" ? "pre" : "span");
  content.className = "message-content";
  content.textContent = message.content;
  row.append(content);
  const statusText = messageStatusText(message);
  if (statusText) {
    const status = document.createElement("span");
    status.className = "message-status";
    status.setAttribute("role", "status");
    status.textContent = statusText;
    row.append(status);
  }
  if (message.generationMode && message.role === "assistant") {
    for (const attachment of message.attachments || []) row.append(renderGeneratedImage(attachment));
  } else if ((message.attachments || []).length > 0) {
    const attachments = document.createElement("span");
    attachments.className = "message-attachments";
    attachments.textContent = messageAttachmentText(message);
    row.append(attachments);
  }
  if (!message.streaming && (message.role === "user" || message.role === "assistant")) {
    const actions = document.createElement("div");
    actions.className = "message-actions";
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "message-action message-copy";
    copy.dataset.messageId = message.id;
    copy.setAttribute("aria-label", "Copy message");
    copy.title = "Copy message";
    syncIcon(copy, "copy", false);
    if (message.content) actions.append(copy);
    if (message.role === "assistant" && !message.generationMode &&
        isCurrentModelSession(session) && !currentModelInfo?.codingAgent) {
      const regenerate = document.createElement("button");
      regenerate.type = "button";
      regenerate.className = "message-action message-regenerate";
      regenerate.dataset.messageId = message.id;
      regenerate.setAttribute("aria-label", "Regenerate response");
      regenerate.title = "Regenerate response";
      regenerate.disabled = shouldDisableControl();
      syncIcon(regenerate, "regenerate", false);
      actions.append(regenerate);
    }
    // Streaming answers have no actions; final actions follow the entire body.
    if (actions.childElementCount) row.append(actions);
  }
  return row;
}

async function fetchChatModel() {
  const result = await fetchModelInfo();
  if (result.model.codingAgent && !codingModules) {
    const [agent, execution] = await Promise.all([
      import("./coding-agent.js"), import("./coding-execution.js")
    ]);
    codingModules = { ...agent, ...execution };
  }
  return result;
}

function codingWorkspaceFor(session) {
  if (!isCodingSession(session)) return null;
  return session.codingWorkspace ??= new codingModules.CodingWorkspace();
}

function codingExecutorFor(session, workspace) {
  return session.codingExecutor ??= new codingModules.CodingExecutor(
    workspace, codingExecutionFor(workspace));
}

async function beginCodingRun(session, executor, history, etag, action, fields, signal) {
  signal.throwIfAborted();
  for (;;) {
    session.codingClient ??= await codingModules.createCodingClient(
      executor, history, etag, session.codingSettings);
    signal.throwIfAborted();
    const client = session.codingClient;
    try {
      return { client, run: await client.start(action, fields) };
    } catch (error) {
      if (error.code !== "AGENT_NOT_FOUND") throw error;
      session.codingClient = null;
    }
  }
}

function releaseCodingSession(session, keepalive = false) {
  const client = session?.codingClient;
  if (!client) return;
  session.codingClient = null;
  void client.release(keepalive).catch(error => {
    if (!keepalive) showErrorDialog("Could not release server conversation", error.message);
  });
}

function codingExecutionFor(workspace) {
  codingExecution ??= new codingModules.CodingExecution({
    onError: message => showErrorDialog("Run window", message),
    canDownload: () => !shouldDisableControl() && canDownloadSession(activeSession()),
    getDownload: () => sessionDownload(activeSession())
  });
  codingExecution.select(workspace);
  return codingExecution;
}

function isConversationAtBottom(scrollTop) {
  return chat.scrollHeight - chat.clientHeight - scrollTop <= 24;
}

function setCodingProgress(text = "") {
  if (codingProgress.textContent === text && codingProgress.hidden === !text) return;
  // Showing this row shrinks the conversation pane. Check the reader's
  // position before the resize so the next output still follows the bottom.
  const wasAtBottom = isConversationAtBottom(chat.scrollTop);
  codingProgress.hidden = !text;
  codingProgress.textContent = text;
  if (wasAtBottom) chat.scrollTop = chat.scrollHeight;
}

function renderConversation(session, { forceBottom = false, streamingMessage = null, delta = null } = {}) {
  openChatView.textContent = currentModelInfo?.codingAgent ? "Code" : "Chat";
  const codingWorkspace = codingWorkspaceFor(session);
  for (const button of runWindowButtons) button.hidden = !codingWorkspace;
  updateCompactHistoryButtons(shouldDisableControl());
  if (codingExecution) codingExecution.select(codingWorkspace);
  const previousScrollTop = chat.scrollTop;
  const wasAtBottom = isConversationAtBottom(previousScrollTop);
  const streamingContent = streamingMessage
    ? chat.querySelector(`[data-message-id="${CSS.escape(streamingMessage.id)}"] .message-content`)
    : null;
  if (streamingContent) {
    // Keep completed-message buttons connected across incoming tokens: a full
    // render can discard a pointer-down target and async clipboard feedback.
    const followOutput = streamingContent instanceof HTMLPreElement &&
      streamingContent.scrollHeight - streamingContent.clientHeight - streamingContent.scrollTop <= 8;
    if (delta !== null && streamingContent.firstChild instanceof Text)
      streamingContent.firstChild.appendData(delta);
    else streamingContent.textContent = streamingMessage.content;
    if (followOutput) streamingContent.scrollTop = streamingContent.scrollHeight;
    const label = streamingContent.parentElement.querySelector(".message-label");
    if (label && label.textContent !== streamingMessage.label) label.textContent = streamingMessage.label;
  } else if (streamingMessage && session.messages.at(-1) === streamingMessage &&
      chat.lastElementChild?.dataset.messageId === session.messages.at(-2)?.id) {
    chat.append(renderMessage(streamingMessage, session));
  } else {
    const fragment = document.createDocumentFragment();
    for (const message of session.messages) {
      fragment.append(renderMessage(message, session));
    }
    chat.replaceChildren(fragment);
  }
  chat.scrollTop = forceBottom || wasAtBottom ? chat.scrollHeight : previousScrollTop;
}

async function copyMessage(message, button) {
  try {
    await copyText(message.content);
    syncIcon(button, "check", false);
    button.setAttribute("aria-label", "Copied");
    button.title = "Copied";
    button.focus();
  } catch {
    button.setAttribute("aria-label", "Copy failed");
    button.title = "Copy failed";
  }
}

chat.addEventListener("click", (event) => {
  const button = event.target instanceof Element
    ? event.target.closest(".message-action") : null;
  if (!(button instanceof HTMLButtonElement)) return;
  const session = activeSession();
  const message = session?.messages.find((item) => item.id === button.dataset.messageId);
  if (!message || message.streaming) return;
  if (button.classList.contains("message-copy")) {
    void copyMessage(message, button);
  } else if (button.classList.contains("message-regenerate")) {
    void handleSend(message.id);
  }
});

function addSession(session, setActive = false) {
  sessions.set(session.id, session);
  if (setActive) {
    releaseSessionHistory(activeSession());
    activeSessionId = session.id;
  }
  renderSessionList();
}

function createActiveSession() {
  if (shouldDisableControl()) return;
  if (!currentModelInfo) {
    renderRuntimeDiagnostic("Model information is unavailable. Chat is disabled.");
    return;
  }
  const current = activeSession();
  if (
    current &&
    !current.isPersisted &&
    !hasCompletedHistory(current) &&
    current.draftPrompt === "" &&
    current.draftFiles.length === 0 &&
    !current.codingWorkspace?.fileCount
  ) {
    current.messages = [];
    renderConversation(current);
    renderSessionList();
    promptInput.focus();
    return;
  }

  addSession(makeSession(false, currentModelInfo), true);
  setComposerDraftFromActive(activeSession());
  renderConversation(activeSession());
  promptInput.focus();
}

function closeSessionsDialog() {
  if (sessionsDialog.open) {
    sessionsDialog.close();
  }
}

function showSessionsDialog() {
  if (initializationActive) return;
  sessionsDialogFocusReturn = document.activeElement;
  renderSessionList();
  sessionsDialog.showModal();
}

function showConfirm(message, acceptLabel, onConfirm) {
  if (shouldDisableControl()) return;
  pendingConfirmation = onConfirm;
  confirmFocusReturn = document.activeElement;
  confirmMessage.textContent = message;
  confirmAccept.textContent = acceptLabel;
  confirmDialog.showModal();
}

function dismissConfirm() {
  pendingConfirmation = null;
}

function applyDeleteSession(sessionId) {
  const target = sessions.get(sessionId);
  if (!target || shouldDisableControl()) return;
  const wasActive = sessionId === activeSessionId;

  releaseSessionHistory(target);
  releaseCodingSession(target);
  sessions.delete(sessionId);
  void removeFromStorage(sessionId);

  if (wasActive) {
    const remaining = orderedSessions()
      .filter(isCurrentModelSession)
      .filter((candidate) => candidate.id !== sessionId);
    if (remaining.length > 0) {
      activeSessionId = remaining[0].id;
    } else {
      addSession(makeSession(false, currentModelInfo), true);
    }

    const active = activeSession();
    setComposerDraftFromActive(active);
    renderConversation(active);
  }

  if (!wasActive) {
    const active = activeSession();
    if (active) {
      renderConversation(active);
    }
  }

  if (activeSessionId === sessionId) {
    activeSessionId = sessions.values().next().value?.id || null;
  }

  renderSessionList();
}

async function clearAllSessions() {
  for (const session of sessions.values()) {
    releaseSessionHistory(session);
    releaseCodingSession(session);
  }
  sessions.clear();
  clearLanguageHistory();
  await clearStorageSessions();
  activeSessionId = null;
  if (currentModelInfo) {
    addSession(makeSession(false, currentModelInfo), true);
  }
  const active = activeSession();
  setComposerDraftFromActive(active);
  if (active) {
    renderConversation(active);
  } else {
    promptInput.value = "";
    filesContainer.replaceChildren();
    if (startupModelInfoDiagnostic !== null) {
      renderRuntimeDiagnostic(startupModelInfoDiagnostic);
    } else {
      chat.replaceChildren();
    }
  }
  renderSessionList();
  clearPersistenceNotice();
}

function prepareRequestState(preflightToken = null) {
  requestActive = true;
  if (preflightToken === sendPreflightToken) {
    sendPreflightActive = false;
  }
  stopRequested = false;
  activeRequestController = new AbortController();
  setControlDisabled(true);
}

function finishRequestState() {
  requestActive = false;
  sendPreflightActive = false;
  activeRequestController = null;
  activeCodingRun = null;
  stopRequested = false;
  setControlDisabled(false);
  if (!settingsDialog.open && !sessionsDialog.open) promptInput.focus();
  if (activeMenuSessionId) {
    closeSessionMenu();
  }
}

function stopActiveRequest() {
  if (!requestActive || !activeRequestController) return;
  stopRequested = true;
  updateCodingInputControl();
  activeRequestController.abort();
}

// Only completed local messages cross a model change. Neither a response
// lease nor a coding conversation can be rebound to a fresh instance.
function bindSessions(model) {
  for (const session of sessions.values()) {
    if (session.modelKey !== model?.modelKey) {
      session.responseId = null;
      session.responsePrefixCandidate = null;
      session.responseMessageCount = 0;
      session.codingClient = null;
    }
    if (model?.conversationKey && session.conversationKey === model.conversationKey) {
      session.modelKey = model.modelKey;
      session.modelDisplayName = model.modelDisplayName;
    }
  }
  if (model?.modelKey !== currentModelInfo?.modelKey) {
    currentResponseLease?.keepalive.pause();
    currentResponseLease = undefined;
  }
}

function selectCurrentModel(model, preservedDraft, diagnostic) {
  bindSessions(model);
  currentModelInfo = model;
  modelInfoReady = true;
  startupModelInfoDiagnostic = null;
  let next = [...sessions.values()]
    .filter(isCurrentModelSession)
    .sort((left, right) => (right.updatedAt ?? 0) - (left.updatedAt ?? 0))[0];
  if (!next) {
    next = makeSession(false, currentModelInfo);
    sessions.set(next.id, next);
  }
  activeSessionId = next.id;
  if (preservedDraft !== undefined) {
    next.draftPrompt = preservedDraft;
    next.draftFiles = [];
  }
  setComposerDraftFromActive(next);
  renderConversation(next, { forceBottom: true });
  if (diagnostic) appendInlineDiagnostic(next, diagnostic);
  renderSessionList();
}

function regenerationTarget(session, messageId) {
  const responseIndex = session.messages.findIndex((message) =>
    message.id === messageId && message.role === "assistant" && !message.streaming
  );
  if (responseIndex < 0) return null;
  const prefix = completedMessages({ messages: session.messages.slice(0, responseIndex) });
  const userMessage = prefix.findLast(message => !message.generationMode);
  if (userMessage?.role !== "user") return null;
  return { prefix, userMessage };
}

function appendCodingOutput(session, message, role, delta, label) {
  if (!message) {
    message = {
      id: newLocalId(), role, content: "", createdAt: nowStamp(),
      codingTrace: true, streaming: true
    };
    session.messages.push(message);
  }
  message.content += delta;
  message.label = label;
  renderConversation(session, { streamingMessage: message, delta });
  return message;
}

function appendCodingEvent(session, label, value) {
  const message = {
    id: newLocalId(), role: "coding-output", label, codingTrace: true,
    content: JSON.stringify(value, null, 2), createdAt: nowStamp()
  };
  session.messages.push(message);
  renderConversation(session, { streamingMessage: message });
}

async function waitForConversationPaint() {
  if (document.hidden) return;
  // Leave a paint opportunity between callbacks. A background tab may
  // suspend animation frames, so release the send when visibility changes.
  await new Promise(resolve => {
    let frame = requestAnimationFrame(() => { frame = requestAnimationFrame(ready); });
    function ready() {
      cancelAnimationFrame(frame);
      document.removeEventListener("visibilitychange", ready);
      resolve();
    }
    document.addEventListener("visibilitychange", ready);
  });
}

async function handleCodingRequest({
  session, prompt, preflight, controls, previousMessages, isFirstCompletedMessage, removeUnacceptedMessage
}) {
  const workspace = codingWorkspaceFor(session);
  const execution = codingExecutionFor(workspace);
  const initialWorkspaceRevision = workspace.revision;
  const signal = activeRequestController.signal;
  let accepted = false;
  let assistant = null;
  let reasoning = null;
  let tool = null;
  let resultCount = 0;
  let promptTokens = 0;
  let completionTokens = 0;
  let usageEvents = 0;

  function appendOutput(message, role, delta, label) {
    return signal.aborted ? message : appendCodingOutput(session, message, role, delta, label);
  }

  function finishStep() {
    for (const message of [assistant, reasoning, tool]) {
      if (message) delete message.streaming;
    }
    assistant = reasoning = tool = null;
  }

  try {
    const executor = codingExecutorFor(session, workspace);
    const { client, run } = await beginCodingRun(session, executor, previousMessages,
      preflight.etag, "/runs", { input: codingModules.codingPrompt(prompt, workspace),
        sampling: controls }, signal);
    if (!session.titleIsDerived && isFirstCompletedMessage) {
      session.title = deriveTitleFromFirstPrompt(prompt, []);
      session.titleIsDerived = true;
    }
    session.draftPrompt = "";
    accepted = true;
    void persistSession(session);
    activeCodingRun = { client, id: run.id, session };
    updateCodingInputControl();

    let summarizing = false;
    const result = await codingModules.observeCodingRun(client, run, executor, signal, {
      onInput(value) {
        finishStep();
        summarizing = value.summary;
        appendCodingEvent(session, summarizing ? "Compaction LLM input" : "LLM input", value);
        return waitForConversationPaint();
      },
      onText(delta) {
        assistant = summarizing
          ? appendOutput(assistant, "coding-output", delta, "LLM output")
          : appendOutput(assistant, "assistant", delta);
      },
      onReasoning(delta) {
        reasoning = appendOutput(reasoning, "coding-output", delta, "Reasoning");
      },
      onToolCall(name, delta) {
        tool = appendOutput(tool, "coding-output", delta, name ? `Tool call · ${name}` : "Tool call");
      },
      onFinish: value => appendCodingEvent(session, "LLM response status", value),
      onPromptInput: value => appendCodingEvent(session, "Prompt check input", value),
      onStopError: error => appendInlineDiagnostic(session, error.message),
      onCompaction(value) {
        finishStep();
        if (value.notice) appendInlineDiagnostic(session, value.notice, "notice");
        else applyMessage(session, { id: newLocalId(), role: "compaction",
          content: value.content, createdAt: nowStamp() });
      },
      onToolResult(name, result) {
        ++resultCount;
        finishStep();
        const output = {
          id: newLocalId(), role: "coding-output", codingTrace: true, createdAt: nowStamp(),
          label: `Tool result · ${name} · ${result.ok ? "Succeeded" : "Failed"}`,
          content: JSON.stringify(result, null, 2)
        };
        session.messages.push(output);
        renderConversation(session, { streamingMessage: output });
      },
      onProgress(value) {
        setCodingProgress(value === "Generating" ? "" : value === "Prefilling"
          ? "Generating (prefilling)…" : `Running ${value.replaceAll("_", " ")}…`);
      },
      onUsage(usage) {
        if (!Number.isSafeInteger(usage.prompt_tokens) ||
            !Number.isSafeInteger(usage.completion_tokens)) return;
        promptTokens += usage.prompt_tokens;
        completionTokens += usage.completion_tokens;
        ++usageEvents;
      }
    });
    if (workspace.revision !== initialWorkspaceRevision) execution.refreshPreview(workspace);
    if (result.text && !assistant) assistant = appendOutput(null, "assistant", result.text);
    if (assistant) {
      assistant.content = result.text;
      delete assistant.codingTrace;
    }
    finishStep();
    if (!resultCount) session.messages.push({
      id: newLocalId(), role: "coding-output", codingTrace: true, createdAt: nowStamp(),
      label: "Tool usage", content: "No tools were used in this turn."
    });
    if (generationEffective && usageEvents > 0) {
      generationEffective.textContent =
        `Coding turn: ${promptTokens} prompt and ${completionTokens} generated tokens across ${usageEvents} requests.`;
    }
    renderConversation(session);
    await persistSession(session);
  } catch (error) {
    finishStep();
    if (!accepted) {
      removeUnacceptedMessage();
      session.draftPrompt = prompt;
    }
    if (error?.code === "CAPACITY_EXCEEDED" && hasCompletedHistory(session))
      error.message += " Use Compact to reduce the conversation context before trying again.";
    appendInlineDiagnostic(session, signal.aborted ? "Stopped."
      : error instanceof TypeError ? "The coding connection ended unexpectedly."
      : error instanceof Error ? error.message : "The coding request failed.");
    if (!signal.aborted) {
      activeRequestController?.abort();
      showCapacityError(error);
    }
    if (accepted) await persistSession(session);
  } finally {
    setCodingProgress();
    finishRequestState();
  }
}

async function handleCompactHistory(mode, session) {
  if (shouldDisableControl() || activeSession() !== session || !hasCompactableHistory(session)) return;
  const workspace = codingWorkspaceFor(session);
  if (!workspace) return;
  const token = beginSendPreflight();
  let started = false;
  const streams = new Map();

  function finishStreams() {
    for (const message of streams.values()) delete message.streaming;
    streams.clear();
  }

  function appendEvent(label, value) {
    finishStreams();
    appendCodingEvent(session, label, value);
  }

  function appendInput(label, value) {
    appendEvent(label, value);
    return waitForConversationPaint();
  }

  function appendStream(key, label, delta) {
    streams.set(key, appendCodingOutput(session, streams.get(key), "coding-output", delta, label));
  }

  try {
    const displayedHistory = textMessages(session);
    const controls = generationOptions();
    const preflight = await fetchChatModel();
    if (token !== sendPreflightToken || activeSession() !== session ||
        preflight.model.modelKey !== session.modelKey || !preflight.model.codingAgent) {
      appendInlineDiagnostic(session, "The active model or conversation changed. Compaction was skipped.", "notice");
      return;
    }
    prepareRequestState(token);
    started = true;
    chat.scrollTop = chat.scrollHeight;
    const signal = activeRequestController.signal;
    const executor = codingExecutorFor(session, workspace);
    const { client, run } = await beginCodingRun(session, executor, displayedHistory,
      preflight.etag, "/compactions", { mode, sampling: controls,
        ...(mode === "full" ? { workspace_files: workspace.compactionFiles() } : {}) }, signal);
    const completed = await codingModules.observeCodingRun(client, run, executor, signal, {
      onInput: value => appendInput("Compaction LLM input", value),
      onPromptInput: value => appendInput("Prompt check input", value),
      onPromptUsage: value => appendEvent("Prompt usage", value),
      onText: delta => appendStream("text", "LLM output", delta),
      onReasoning: delta => appendStream("reasoning", "Reasoning", delta),
      onFinish: value => appendEvent("LLM response status", value),
      onStopError: error => appendInlineDiagnostic(session, error.message)
    });
    const result = completed.compaction ?? { notice: "The conversation did not need compaction." };
    if (!result.notice)
      generationEffective.textContent = `Compaction applied. Context: ${result.prompt_tokens} tokens.`;
    if (result.notice) {
      appendInlineDiagnostic(session, result.notice, "notice");
      return;
    }
    applyMessage(session, { id: newLocalId(), role: "compaction", content: result.content, createdAt: nowStamp() });
    renderConversation(session, { forceBottom: true });
    await persistSession(session);
  } catch (error) {
    if (activeRequestController?.signal.aborted)
      appendInlineDiagnostic(session, "Compaction stopped.", "notice");
    else
      appendInlineDiagnostic(session, error instanceof Error ? error.message : "Compaction failed.");
  } finally {
    finishStreams();
    if (started) finishRequestState();
    else finishSendPreflight(token);
  }
}

async function handleGenerationMode(session, selected) {
  const prompt = promptInput.value;
  const files = session.draftFiles || [];
  if (!isCurrentModelSession(session)) {
    appendInlineDiagnostic(session, "Start a new chat with the configured model.");
    return;
  }
  if ((!prompt.trim() && !files.length) || (prompt.trim() && !selected.textInput) ||
      (files.length && !selected.imageInput)) {
    appendInlineDiagnostic(session, "The input does not match the selected mode.");
    return;
  }

  prepareRequestState();
  const signal = activeRequestController.signal;
  try {
    const { model, etag } = await fetchModelInfo(signal);
    const mode = model.generationModes.find(item => item.id === selected.id);
    if (!mode || model.modelKey !== session.modelKey)
      throw new Error("The generation mode changed. Reload and try again.");

    const user = { id: newLocalId(), role: "user", content: prompt,
      createdAt: nowStamp(), attachments: [] };
    const inputs = files.map(file => ({
      id: file.id, sessionId: session.id, messageId: user.id,
      name: file.name, type: file.type, size: file.size, blob: file.file
    }));
    user.attachments = inputs.map(asStoredAttachment);
    const wire = await buildImageRequest({ messages: [user] }, {}, inputs);
    const content = wire.input[0].content;
    const parts = typeof content === "string" ? [{ type: "input_text", text: content }] : content;
    const bytes = utf8Bytes(JSON.stringify({ mode: mode.id, input: parts }));
    if (bytes > CONVERSATION_BYTES_LIMIT) throw new Error("The input exceeds the request size limit.");
    signal.throwIfAborted();

    if (!session.titleIsDerived && !hasCompletedHistory(session)) {
      session.title = deriveTitleFromFirstPrompt(prompt, user.attachments);
      session.titleIsDerived = true;
    }
    applyMessage(session, { ...user, generationMode: mode.id });
    session.draftPrompt = "";
    session.draftFiles = [];
    setComposerDraftFromActive(session);
    renderConversation(session, { forceBottom: true });
    await persistSession(session, inputs);

    const output = await postGenerationMode(mode, parts, etag, signal);
    signal.throwIfAborted();
    const attachments = [];
    for (const part of output) {
      const answer = { id: newLocalId(), role: "assistant", generationMode: mode.id,
        content: part.text ?? "", createdAt: nowStamp(), attachments: [] };
      if (part.image) {
        const extension = part.image.type === "image/png" ? "png" : "jpg";
        const attachment = { id: newLocalId(), sessionId: session.id, messageId: answer.id,
          name: `Generated image.${extension}`, type: part.image.type, size: part.image.size,
          blob: part.image };
        attachments.push(attachment);
        answer.attachments.push(asStoredAttachment(attachment));
      }
      applyMessage(session, answer);
    }
    await persistSession(session, attachments);
    renderConversation(session, { forceBottom: true });
  } catch (error) {
    if (signal.aborted) {
      appendInlineDiagnostic(session, "Stopped.", "notice");
    } else {
      appendInlineDiagnostic(session, error instanceof Error ? error.message : "Generation failed.");
    }
  } finally {
    finishRequestState();
  }
}

async function importCodingDraft(session) {
  const workspace = codingWorkspaceFor(session);
  if (!workspace) {
    showErrorDialog("Could not add files", "Open a Code conversation for the current model first.");
    return false;
  }
  const imports = new Map();
  const overwritten = new Set();
  for (const { file } of session.draftFiles) {
    if (imports.has(file.name) || workspace.hasFile(file.name)) overwritten.add(file.name);
    imports.set(file.name, file);
  }
  if (overwritten.size) {
    const names = [...overwritten].map(name => JSON.stringify(name)).join(", ");
    const confirmed = await new Promise(resolve => {
      showConfirm(`Overwrite workspace files ${names}? The last dropped file with each name will be used.`,
        "Overwrite", () => resolve(true));
      confirmDialog.addEventListener("close", () => resolve(false), { once: true });
    });
    if (!confirmed) return false;
  }

  codingFileImportActive = true;
  setControlDisabled(true);
  try {
    await workspace.importFiles([...imports.values()]);
    session.draftFiles = [];
    renderFiles(session);
    const execution = codingExecutionFor(workspace);
    execution.filesChanged(workspace);
    execution.refreshPreview(workspace);
    return true;
  } catch (error) {
    showErrorDialog("Could not add files", error instanceof Error ? error.message : "A file could not be read.");
    return false;
  } finally {
    codingFileImportActive = false;
    setControlDisabled(shouldDisableControl());
  }
}

async function handleSend(regenerateMessageId = null) {
  if (requestActive) {
    if (regenerateMessageId === null) stopActiveRequest();
    return;
  }
  if (shouldDisableControl() || confirmDialog.open) return;
  const session = activeSession();
  if (!session) return;
  if (session.conversationKey && !isCurrentModelSession(session)) {
    appendInlineDiagnostic(session, "Load this chat’s model in Models to continue.");
    return;
  }
  const selected = selectedGenerationMode();
  if (selected && regenerateMessageId === null) {
    await handleGenerationMode(session, selected);
    return;
  }
  if (currentModelInfo?.textGeneration === false) return;
  const isCoding = currentModelInfo?.codingAgent === true;
  if (isCoding && regenerateMessageId !== null) return;
  const previousMessages = isCoding ? textMessages(session) : null;

  const regeneration = regenerateMessageId === null
    ? null : regenerationTarget(session, regenerateMessageId);
  if (regenerateMessageId !== null && !regeneration) return;
  if (!regeneration) storeComposerDraft(session);
  const prompt = regeneration?.userMessage.content ??
    session.draftPrompt ?? promptInput.value ?? "";
  if (isLegacySession(session)) {
    appendInlineDiagnostic(
      session,
      "This unknown-model legacy session is read-only."
    );
    return;
  }
  const draftFiles = regeneration ? [] : session.draftFiles ?? [];
  const draftImages = isCoding ? [] : draftFiles;
  const currentImages = regeneration?.userMessage.attachments || draftImages;
  if (!hasUserContent(prompt, isCoding ? draftFiles : currentImages)) {
    appendInlineDiagnostic(session, "User message content must not be blank.");
    return;
  }
  const priorImages = historicalAttachments(
    regeneration ? { messages: regeneration.prefix } : session);
  const hasImages = priorImages.length > 0 || draftImages.length > 0;
  if (hasImages && isCoding) {
    appendInlineDiagnostic(session, "Coding mode uses text conversations. Start a new chat for coding.");
    return;
  }
  if (hasImages && !currentModelInfo?.imageInput) {
    appendInlineDiagnostic(
      session,
      "This session contains attachments and is read-only for text generation."
    );
    return;
  }
  if (isCoding && draftFiles.length) {
    if (!await importCodingDraft(session)) return;
    if (!prompt.trim()) {
      promptInput.focus();
      return;
    }
  }

  const userMessage = regeneration?.userMessage || {
    id: newLocalId(),
    role: "user",
    content: prompt,
    createdAt: nowStamp(),
    attachments: []
  };
  const newImages = draftImages.map((image) => ({
    id: image.id, sessionId: session.id, messageId: userMessage.id,
    name: image.name, type: image.type, size: image.size,
    blob: image.file
  }));
  if (!regeneration) userMessage.attachments = newImages.map(asStoredAttachment);
  const candidateSession = {
    ...session,
    messages: regeneration ? regeneration.prefix : [...session.messages, userMessage],
    ...(regeneration ? { responseId: null, responseMessageCount: 0 } : {})
  };
  const preflightToken = beginSendPreflight();
  let requestBody;
  let controls;
  try {
    controls = generationOptions();
    if (!isCoding) {
      requestBody = hasImages
        ? await buildImageRequest(candidateSession, controls, newImages)
        : buildResponsesRequest(candidateSession, controls);
      requestBody.include_reasoning = true;
      if (!hasImages) requestBody.retention_seconds = BROWSER_RESPONSE_RETENTION_SECONDS;
    }
  } catch (error) {
    finishSendPreflight(preflightToken);
    appendInlineDiagnostic(session, error.message);
    return;
  }
  for (const message of textMessages(candidateSession)) {
    if (message.role === "user" &&
        !hasUserContent(message.content, message.attachments)) {
      finishSendPreflight(preflightToken);
      appendInlineDiagnostic(
        session,
        "A stored user message must not be blank."
      );
      return;
    }
  }

  let requestJson;
  try {
    requestJson = isCoding ? "" : JSON.stringify(requestBody);
  } catch {
    finishSendPreflight(preflightToken);
    appendInlineDiagnostic(session, "The conversation cannot be serialized as JSON.");
    return;
  }
  if (utf8Bytes(requestJson) > CONVERSATION_BYTES_LIMIT) {
    finishSendPreflight(preflightToken);
    appendInlineDiagnostic(
      session,
      `The request JSON is limited to ${CONVERSATION_BYTES_LIMIT} UTF-8 bytes.`
    );
    return;
  }

  const preflightSessionId = session.id;
  const isFirstCompletedMessage = !hasCompletedHistory(session);
  const previousUpdatedAt = session.updatedAt;
  if (!regeneration) {
    applyMessage(session, userMessage);
    renderConversation(session, { forceBottom: true });
    promptInput.value = "";
  }
  const removeUnacceptedMessage = () => {
    if (regeneration) return;
    session.messages = session.messages.filter((message) => message !== userMessage);
    session.updatedAt = previousUpdatedAt;
    reorderSessionsByActivity();
    renderConversation(session);
    if (activeSession() === session) promptInput.value = prompt;
  };
  let preflight;
  try {
    preflight = await fetchChatModel();
  } catch (error) {
    finishSendPreflight(preflightToken);
    removeUnacceptedMessage();
    appendInlineDiagnostic(
      session,
      error instanceof Error
        ? error.message
        : "Model information is unavailable. Chat is disabled."
    );
    return;
  }

  if (
    preflightToken !== sendPreflightToken ||
    activeSessionId !== preflightSessionId ||
    activeSession() !== session
  ) {
    finishSendPreflight(preflightToken);
    removeUnacceptedMessage();
    renderRuntimeDiagnostic("The active session changed during model verification. Send again.");
    return;
  }

  if (
    !currentModelInfo ||
    preflight.model.modelKey !== currentModelInfo.modelKey ||
    preflight.model.codingAgent !== isCoding ||
    session.modelKey !== preflight.model.modelKey
  ) {
    removeUnacceptedMessage();
    selectCurrentModel(
      preflight.model,
      regeneration ? session.draftPrompt : prompt,
      "The loaded model changed. Review the preserved draft and send again."
    );
    finishSendPreflight(preflightToken);
    return;
  }

  // A display-name change does not detach history for an unchanged semantic key.
  currentModelInfo = preflight.model;
  prepareRequestState(preflightToken);
  if (isCoding) {
    await handleCodingRequest({
      session, prompt, preflight, controls, previousMessages, isFirstCompletedMessage, removeUnacceptedMessage
    });
    return;
  }
  let pendingAssistant = null;
  let pendingReasoning = null;
  let candidateCommitted = false;
  let createdResponseId;
  let replacedTranscript = null;
  try {
    if (!regeneration) await waitForConversationPaint();
    activeRequestController.signal.throwIfAborted();
    const sendResponse = body =>
      postResponses(body, preflight.etag, activeRequestController.signal, "/vulformer/v1/responses");
    let response = await sendResponse(requestJson);
    if (response.status === 404 && requestBody.previous_response_id) {
      const diagnostic = await readDiagnostic(response);
      if (diagnostic.code === "RESPONSE_EXPIRED" ||
          diagnostic.code === "RESPONSE_NOT_FOUND") {
        // 404 is a pre-admission rejection. Reconstruct the exact local
        // transcript once; an admitted request is never replayed.
        requestBody = {
          ...requestBody,
          input: textMessages(candidateSession)
            .map(({ role, content }) => ({ role, content }))
        };
        delete requestBody.previous_response_id;
        response = await sendResponse(JSON.stringify(requestBody));
        appendInlineDiagnostic(session, "Server history expired; rebuilt from local messages.");
      }
    }

    if (response.status !== 200) {
      const diagnostic = await readDiagnostic(response);
      if (response.status === 412 && diagnostic.code === "MODEL_CHANGED") {
        const replacement = await fetchModelInfo();
        removeUnacceptedMessage();
        selectCurrentModel(
          replacement.model,
          regeneration ? session.draftPrompt : prompt,
          "The loaded model changed. Review the preserved draft and send again."
        );
        return;
      }
      const error = new Error(requestErrorMessage(diagnostic.code, diagnostic.message));
      error.code = diagnostic.code;
      throw error;
    }

    validateEventStreamResponse(response);

    if (!session.titleIsDerived && isFirstCompletedMessage) {
      session.title = deriveTitleFromFirstPrompt(prompt, userMessage.attachments);
      session.titleIsDerived = true;
    }
    if (regeneration) {
      replacedTranscript = {
        messages: session.messages,
        responseId: session.responseId,
        responseMessageCount: session.responseMessageCount,
        updatedAt: session.updatedAt
      };
      session.messages = [...regeneration.prefix];
      session.responseId = null;
      session.responseMessageCount = 0;
      session.updatedAt = nowStamp();
      reorderSessionsByActivity();
    } else {
      session.draftPrompt = "";
      session.draftFiles = [];
      setComposerDraftFromActive(session);
    }
    candidateCommitted = true;
    renderConversation(session);
    await persistSession(session, newImages);

    pendingAssistant = {
      id: newLocalId(),
      role: "assistant",
      content: "",
      createdAt: nowStamp(),
      attachments: [],
      streaming: true
    };
    applyMessage(session, pendingAssistant);
    renderConversation(session);

    const previousResponseId = session.responseId || replacedTranscript?.responseId;
    const state = await readResponsesStream(response, {
      modelKey: session.modelKey,
      onCreated(id) {
        createdResponseId = id;
      },
      onReasoning(delta) {
        if (stopRequested) return;
        if (!pendingReasoning) {
          pendingReasoning = {
            id: newLocalId(), role: "coding-output", label: "Reasoning",
            content: "", createdAt: nowStamp(), codingTrace: true, streaming: true
          };
          session.messages.splice(session.messages.indexOf(pendingAssistant), 0, pendingReasoning);
        }
        pendingReasoning.content += delta;
        renderConversation(session, { streamingMessage: pendingReasoning, delta });
      },
      onDelta(_delta, text) {
        if (stopRequested) return;
        pendingAssistant.content = text;
        renderConversation(session, { streamingMessage: pendingAssistant });
      }
    });

    delete pendingAssistant.streaming;
    pendingAssistant.finishReason = state.finishReason;
    if (pendingReasoning) delete pendingReasoning.streaming;
    releaseServerResponse(previousResponseId);
    session.responseId = hasImages ? null : state.responseId;
    session.responseMessageCount = hasImages ? 0 : textMessages(session).length;
    if (!hasImages) {
      createdResponseId = undefined;
      const seconds = state.effective.retention_seconds;
      if (Number.isSafeInteger(seconds) && seconds > 0 &&
          seconds <= BROWSER_RESPONSE_RETENTION_SECONDS) {
        currentResponseLease = {
          id: state.responseId, keepalive: maintainResponseLease(state.responseId, seconds)
        };
      }
    }
    if (generationEffective) {
      const effective = state.effective;
      generationEffective.textContent =
        `Effective: temperature ${effective.temperature}, top-p ${effective.top_p}, ` +
        `top-k ${effective.vulformer_top_k}, seed ${effective.vulformer_seed ?? "random/default"}; ` +
        `reused ${effective.vulformer_reused_prompt_tokens} prompt tokens.`;
    }
    renderConversation(session);
    await persistSession(session);
    if (!storageUnavailable) clearPersistenceNotice();
  } catch (error) {
    if (!stopRequested) activeRequestController?.abort();
    if (replacedTranscript && (!stopRequested || !pendingAssistant)) {
      session.messages = replacedTranscript.messages;
      session.responseId = replacedTranscript.responseId;
      session.responseMessageCount = replacedTranscript.responseMessageCount;
      session.updatedAt = replacedTranscript.updatedAt;
      appendInlineDiagnostic(
        session,
        stopRequested ? "Stopped before the response was accepted." :
          error instanceof TypeError ? "The connection ended unexpectedly." :
            error instanceof Error ? error.message : "The request failed."
      );
      await persistSession(session);
    } else if (stopRequested) {
      if (pendingAssistant) {
        // Stop finalizes the displayed prefix as history. Its local status
        // never becomes model text or a fabricated server finish event.
        delete pendingAssistant.streaming;
        pendingAssistant.finishReason = "cancelled";
        if (pendingReasoning) delete pendingReasoning.streaming;
        await persistSession(session);
      } else {
        appendInlineDiagnostic(session, "Stopped before the response was accepted.");
      }
    } else if (pendingAssistant) {
      session.messages = session.messages.filter(
        (message) => message !== pendingAssistant && message !== pendingReasoning
      );
      session.messages.push({
        id: newLocalId(),
        role: "error",
        content:
          error instanceof TypeError
            ? "The connection ended unexpectedly."
            : error instanceof Error
              ? error.message
              : "The request failed.",
        createdAt: nowStamp(),
        attachments: []
      });
    } else {
      appendInlineDiagnostic(
        session,
        error instanceof Error ? error.message : "The request failed before acceptance."
      );
    }
    if (!candidateCommitted && !regeneration) {
      removeUnacceptedMessage();
      session.draftPrompt = prompt;
      promptInput.value = prompt;
    }
    renderConversation(session);
    if (!stopRequested) showCapacityError(error);
  } finally {
    releaseServerResponse(createdResponseId);
    finishRequestState();
  }
}

function wireSessionList(container) {
  container.addEventListener("click", (event) => {
    const target = event.target instanceof Element ? event.target.closest("button") : null;
    if (!(target instanceof HTMLElement)) return;

    const sessionId = target.dataset?.sessionId;
    if (!sessionId) return;

    if (target.matches(".session-title-button")) {
      event.preventDefault();
      if (!shouldDisableControl()) {
        applyActiveSession(sessionId);
      }
      return;
    }

    if (target.matches(".session-menu-button")) {
      event.preventDefault();
      if (shouldDisableControl()) return;
      closeSessionMenu();
      queueMicrotask(() => openSessionMenu(target, sessionId));
    }
  });

  container.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      const target = event.target instanceof Element ? event.target.closest("button") : null;
      if (target?.matches(".session-title-button")) {
        event.preventDefault();
        const sessionId = target.dataset.sessionId;
        if (sessionId) {
          applyActiveSession(sessionId);
        }
      }
      if (target?.matches(".session-menu-button")) {
        event.preventDefault();
        const sessionId = target.dataset.sessionId;
        if (sessionId) {
          queueMicrotask(() => openSessionMenu(target, sessionId));
        }
      }
    }
  });
}

function wireSearchResults(container) {
  container.addEventListener("click", (event) => {
    const target = event.target instanceof Element ? event.target.closest("button") : null;
    if (!(target instanceof HTMLButtonElement)) return;
    const sessionId = target.dataset.sessionId;
    if (!sessionId) return;
    applySearchSelection(sessionId);
  });

  container.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const target = event.target instanceof Element ? event.target.closest("button") : null;
    if (!target) return;
    const sessionId = target.dataset.sessionId;
    if (!sessionId) return;
    event.preventDefault();
    applySearchSelection(sessionId);
  });
}

function syncSettingsDialog() {
  generationTopK.disabled = currentModelInfo?.codingAgent === true;
  generationTopK.title = generationTopK.disabled ? "Coding mode uses the server's top-k." : "";
  if (!appearanceSelect.value) {
    appearanceSelect.value = appearance;
  }
  const session = activeSession();
  agentSettingsPanel.hidden = !currentModelInfo?.codingAgent;
  if (session && !agentSettingsPanel.hidden) {
    const settings = session.codingClient?.settings ?? session.codingSettings;
    agentRetention.value = settings?.retention_seconds ?? "";
    agentAutoCompact.checked = settings?.auto_compact ?? true;
    agentRelease.disabled = !session.codingClient || requestActive;
  }
}

async function changeAgentSettings() {
  const session = activeSession();
  if (!session || !agentRetention.reportValidity()) return;
  const settings = { auto_compact: agentAutoCompact.checked };
  if (agentRetention.value) settings.retention_seconds = agentRetention.valueAsNumber;
  try {
    session.codingSettings = session.codingClient
      ? await session.codingClient.settingsUpdate(settings) : settings;
  } catch (error) {
    if (error.code === "AGENT_NOT_FOUND") {
      session.codingClient = null;
      session.codingSettings = settings;
    } else {
      showErrorDialog("Could not change agent settings", error.message);
    }
  }
  syncSettingsDialog();
}

agentRetention.addEventListener("change", () => void changeAgentSettings());
agentAutoCompact.addEventListener("change", () => void changeAgentSettings());
agentRelease.addEventListener("click", () => {
  if (requestActive) return;
  releaseCodingSession(activeSession());
  syncSettingsDialog();
});

generationReset.addEventListener("click", () => {
  for (const control of [generationTemperature, generationTopP,
                         generationTopK, generationSeed, generationMaxTokens]) {
    control.value = "";
  }
  generationEffective.textContent =
    "Effective values appear after a completed response.";
});

function openSettingsDialog(event = null) {
  const opener = event?.currentTarget || null;
  settingsOpenButton = sessionsDialog.open ? sessionsToggle : opener;
  syncSettingsDialog();
  if (sessionsDialog.open) {
    sessionsDialog.close();
  }
  settingsDialog.showModal();
  pendingSettingsClose = false;
}

function closeSettingsDialog() {
  if (settingsDialog.open) {
    settingsDialog.close();
  }
}

function promptResizeBounds() {
  const minimum = Math.ceil(parseFloat(getComputedStyle(promptInput).minHeight));
  const chatMinimum = parseFloat(getComputedStyle(chat).minHeight);
  const composerChrome = composer.getBoundingClientRect().height -
    promptInput.getBoundingClientRect().height;
  const maximum = Math.max(minimum, Math.floor(
    chatShell.clientHeight - composerResizeHandle.offsetHeight -
    chatMinimum - composerChrome
  ));
  return { minimum, maximum };
}

attachVerticalResize(composerResizeHandle, promptInput, chatShell, promptResizeBounds);

generationMode.addEventListener("change", () => setControlDisabled(shouldDisableControl()));

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  void handleSend();
});

sendButton.addEventListener("click", () => {
  void handleSend();
});

async function addCodingInput() {
  const run = activeCodingRun;
  const input = promptInput.value;
  if (!run || run.sending || stopRequested || !input.trim()) return;
  run.sending = true;
  updateCodingInputControl();
  try {
    await run.client.input(run.id, input);
    applyMessage(run.session, { id: newLocalId(), role: "user", content: input, createdAt: nowStamp() });
    if (promptInput.value === input) {
      run.session.draftPrompt = "";
      promptInput.value = "";
    }
    await persistSession(run.session);
  } catch (error) {
    appendInlineDiagnostic(run.session, error.message);
  } finally {
    run.sending = false;
    updateCodingInputControl();
  }
}

addCodingInputButton.addEventListener("click", () => void addCodingInput());

promptInput.addEventListener("input", () => {
  const session = activeSession();
  if (!session) return;
  session.draftPrompt = promptInput.value;
  updateCodingInputControl();
});

promptInput.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || !event.ctrlKey || event.isComposing) return;
  event.preventDefault();
  if (activeCodingRun) void addCodingInput();
  else void handleSend();
});

promptInput.addEventListener("dragover", (event) => {
  if (!event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = shouldDisableControl() ? "none" : "copy";
});

promptInput.addEventListener("drop", (event) => {
  if (!event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  if (shouldDisableControl() || confirmDialog.open) return;
  const session = activeSession();
  if (!session) return;
  const files = [...event.dataTransfer.files];
  if (files.length === 0) return;
  if (currentModelInfo?.codingAgent) {
    if (!codingWorkspaceFor(session)) {
      showErrorDialog("Could not add files", "Open a Code conversation for the current model first.");
      return;
    }
    session.draftFiles.push(...files.map(createDraftFile));
    renderFiles(session);
    return;
  }
  if (files.some((file) => !isSupportedImage(file))) {
    showErrorDialog("Unsupported file format", "Only PNG and JPEG images are supported.");
    return;
  }
  const mode = selectedGenerationMode();
  if (mode && !mode.imageInput) {
    showErrorDialog("Image input unavailable", "The selected mode does not accept images.");
    return;
  }
  if (!mode && !currentModelInfo?.imageInput) {
    showErrorDialog("Image projector required",
      "Image input requires --mmproj. Restart vulformer-server with --mmproj and the matching projector file.");
    return;
  }
  session.draftFiles.push(...files.map(createDraftFile));
  renderFiles(session);
});

for (const button of runWindowButtons) {
  const mobile = button.id === "openRunWindowMobile";
  syncIcon(button, "runWindow", true, "Open run window");
  button.addEventListener("click", () => {
    const workspace = codingWorkspaceFor(activeSession());
    if (!workspace) return;
    if (mobile) closeSessionsDialog();
    codingExecutionFor(workspace).open();
  });
}
for (const button of compactHistoryButtons) {
  syncIcon(button, "compact", true, "Compact");
  button.addEventListener("click", () => {
    if (button.disabled || shouldDisableControl() || compactHistoryDialog.open) return;
    compactDialogSession = activeSession();
    if (button.id === "compactHistoryMobile") closeSessionsDialog();
    compactHistoryDialog.returnValue = "";
    compactHistoryDialog.showModal();
  });
}
compactHistoryDialog.addEventListener("close", () => {
  const session = compactDialogSession;
  compactDialogSession = null;
  const mode = compactHistoryDialog.returnValue;
  if (mode === "micro" || mode === "full") void handleCompactHistory(mode, session);
});
window.addEventListener("pagehide", event => {
  currentResponseLease?.keepalive.pause();
  if (!event.persisted) {
    releasePageResponses();
    for (const session of sessions.values()) releaseCodingSession(session, true);
  }
  if (currentModelInfo?.codingAgent) codingExecution?.close();
});

newChatButton.addEventListener("click", createActiveSession);
newChatMobileButton.addEventListener("click", () => {
  createActiveSession();
  closeSessionsDialog();
});
for (const searchButton of searchButtons) {
  searchButton?.addEventListener("click", (event) => {
    openSearchDialog(event);
  });
}

sidebarToggle.addEventListener("click", () => {
  applySidebarState(!sidebarCollapsed);
});

sessionsToggle.addEventListener("click", () => {
  showSessionsDialog();
});

sessionsDialogClose.addEventListener("click", () => {
  closeSessionsDialog();
});

searchInput?.addEventListener("input", () => {
  renderSearchResults(searchInput.value);
});

searchCloseButton?.addEventListener("click", () => {
  closeSearchDialog();
});

searchDialog?.addEventListener("cancel", (event) => {
  event.preventDefault();
  closeSearchDialog();
});

searchDialog?.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    event.preventDefault();
    closeSearchDialog();
  }
});

sessionsDialog.addEventListener("close", () => {
  if (sessionsDialogFocusReturn && typeof sessionsDialogFocusReturn.focus === "function") {
    sessionsDialogFocusReturn.focus();
  }
  sessionsDialogFocusReturn = null;
});

confirmCancel.addEventListener("click", () => {
  dismissConfirm();
  confirmDialog.close();
});

confirmAccept.addEventListener("click", () => {
  if (pendingConfirmation) {
    const action = pendingConfirmation;
    dismissConfirm();
    action();
  }
  confirmDialog.close();
});

confirmDialog.addEventListener("close", () => {
  dismissConfirm();
  if (confirmFocusReturn && typeof confirmFocusReturn.focus === "function") {
    confirmFocusReturn.focus();
  }
  confirmFocusReturn = null;
});

for (const settingsButton of settingsOpenButtons) {
  if (!settingsButton) continue;
  settingsButton.addEventListener("click", (event) => openSettingsDialog(event));
}

settingsClose.addEventListener("click", () => {
  closeSettingsDialog();
});

appearanceSelect.addEventListener("change", () => {
  setAppearance(appearanceSelect.value);
});

clearSessionsButton.addEventListener("click", () => {
  if (shouldDisableControl()) return;
  closeSettingsDialog();
  showConfirm("Clear all local sessions and Translate language history, then open an empty chat?", "Clear all", async () => {
    await clearAllSessions();
    openSettingsDialog();
  });
});

settingsDialog.addEventListener("close", () => {
  if (settingsOpenButton && typeof settingsOpenButton.focus === "function") {
    settingsOpenButton.focus();
    settingsOpenButton = null;
  }
});

sessionRenameButton.addEventListener("click", () => {
  const sessionId = sessionRenameButton.dataset.targetSessionId;
  if (!sessionId) return;
  closeSessionMenu({ focusAnchor: false });
  const location = sessionMenu.dataset.location || "desktop";
  const session = sessions.get(sessionId);
  if (session) {
    const source = menuAnchor?.dataset?.location || location || "desktop";
    startRename(sessionId, source);
  }
});

for (const [button, format] of [
  [sessionDownloadWorkspaceButton, "workspace"],
  [sessionDownloadHistoryButton, "history"]
]) {
  button.addEventListener("click", () => {
    if (shouldDisableControl() || button.disabled || button.hidden) return;
    const session = sessions.get(activeMenuSessionId);
    if (!(format === "workspace" ? hasWorkspaceFiles(session) : hasDownloadableHistory(session))) return;
    closeSessionMenu({ focusAnchor: true });
    try {
      const { blob, filename } = sessionDownload(session, format);
      downloadBlob(blob, filename);
    } catch (error) {
      showErrorDialog("Download failed", error.message);
    }
  });
}

sessionDeleteButton.addEventListener("click", () => {
  const sessionId = sessionDeleteButton.dataset.targetSessionId;
  if (!sessionId) return;
  const session = sessions.get(sessionId);
  if (!session) {
    closeSessionMenu({ focusAnchor: true });
    return;
  }
  closeSessionMenu({ focusAnchor: false });
  const title = fullSessionTitle(session);
  showConfirm(`Delete ${title}?`, "Delete", () => {
    applyDeleteSession(sessionId);
  });
});

wireSessionList(sessionList);
wireSessionList(sessionListMobile);
wireSessionList(legacySessionList);
wireSessionList(legacySessionListMobile);
wireSearchResults(searchResultsList);
commitMenuDismissListeners();

// A switch may finish while the browser is still processing the last
// event of an accepted response. Apply the latest binding only after that
// response has been committed to its original transcript.
let bindingRevision = 0;
let refreshPending = false;
let localLifecycle = false;

function onModelChange(state) {
  localLifecycle = true;
  if (!chatInitialized || state.phase !== "idle") return;
  if (state.model?.model_key === currentModelInfo?.modelKey && state.state === "serving")
    return;
  refreshPending = true;
  void refreshCurrentModel();
}

async function refreshCurrentModel() {
  if (!chatInitialized || !localLifecycle) return;
  if (shouldDisableControl()) {
    refreshPending = true;
    return;
  }
  refreshPending = false;
  const revision = ++bindingRevision;
  let model, diagnostic;
  try {
    model = (await fetchChatModel()).model;
  } catch (error) {
    if (error.code === "NUMERICAL_TASK") diagnostic = error.message;
    else if (error.code !== "SERVICE_NOT_READY" && error.code !== "NOT_FOUND") return;
  }
  if (revision !== bindingRevision) return;
  if (shouldDisableControl()) {
    refreshPending = true;
    return;
  }
  if (model && model.modelKey === currentModelInfo?.modelKey) return;
  const previous = activeSession();
  if (previous) storeComposerDraft(previous);
  if (model) {
    selectCurrentModel(model);
  } else {
    bindSessions(null);
    currentModelInfo = null;
    modelInfoReady = false;
    startupModelInfoDiagnostic = diagnostic || "Open Models to load a model. Saved conversations remain available.";
    if (previous && hasDownloadableHistory(previous)) renderConversation(previous);
    else renderRuntimeDiagnostic(startupModelInfoDiagnostic);
    renderSessionList();
  }
}

function initializeChat() {
  if (chatInitialized) return;
  chatInitialized = true;
  setControlDisabled(true);

  void (async () => {
    try {
      currentModelInfo = (await fetchChatModel()).model;
      localLifecycle ||= Boolean(currentModelInfo.conversationKey);
      modelInfoReady = true;
      startupModelInfoDiagnostic = null;
    } catch (error) {
      currentModelInfo = null;
      modelInfoReady = false;
      if (error.code === "SERVICE_NOT_READY" || error.code === "NUMERICAL_TASK") {
        localLifecycle = true;
        if (!location.hash) location.replace("#view-models");
      }
      startupModelInfoDiagnostic =
        error instanceof Error
          ? error.message
          : "Model information is unavailable. Chat is disabled.";
    }
    const saved = await loadSavedSessions();
    for (const session of saved) {
      sessions.set(session.id, session);
    }

    if (modelInfoReady) {
      bindSessions(currentModelInfo);
      const draft = makeSession(false, currentModelInfo);
      addSession(draft, true);
      setComposerDraftFromActive(draft);
      renderConversation(draft);
    } else if (startupModelInfoDiagnostic !== null) {
      renderRuntimeDiagnostic(startupModelInfoDiagnostic);
    }

    renderSessionList();
    if (storageUnavailable) {
      setPersistenceNotice();
    }
    initializationActive = false;
    setControlDisabled(false);
  })();
}

function initialize() {
  localStorageAvailable = false;
  ensureStorageAvailable();

  appearance = readStorageMode();
  applyTheme();

  if (window.matchMedia) {
    const media = window.matchMedia(SYSTEM_THEME_QUERY);
    media.addEventListener("change", handleSystemTheme);
  }

  sidebarCollapsed = readSidebarPreference();
  applySidebarState(sidebarCollapsed);
  setAppearance(appearance);
  initializeViewNavigation({ mountChat: initializeChat, onModelChange, onChatReturn: refreshCurrentModel });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && location.hash !== "#view-models") void refreshCurrentModel();
  });
}

initialize();
