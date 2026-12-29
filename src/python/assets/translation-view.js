import { copyText, showCapacityError, showErrorDialog, syncIcon } from "./browser-ui.js";
import { fetchModelInfo, utf8Bytes } from "./responses-client.js";
import { DEFAULT_BLOCK_BYTES, runTranslation, splitTranslationBlocks, withIdleRetry } from "./translation-core.js";

const LANGUAGE_HISTORY_KEY = "vulformer.translate.destination-languages";
const LANGUAGE_HISTORY_LIMIT = 10;
const LAST_STYLE_KEY = "vulformer.translate.style";

export function clearLanguageHistory() {
  try {
    localStorage.removeItem(LANGUAGE_HISTORY_KEY);
  } catch {
    // Clear in-memory history even when browser storage is blocked.
  }
  // The storage event only reaches other documents.
  window.dispatchEvent(new Event("vulformer-language-history-cleared"));
}

// Editable combobox without autocomplete. Navigation previews a history
// entry without replacing the user's text until they explicitly choose it.
function mountLanguageHistory(input, toggle, list) {
  const combo = input.parentElement;
  let active;
  function highlight(option) {
    active?.setAttribute("aria-selected", "false");
    active = option;
    if (active) {
      active.setAttribute("aria-selected", "true");
      input.setAttribute("aria-activedescendant", active.id);
      active.scrollIntoView({ block: "nearest" });
    } else {
      input.removeAttribute("aria-activedescendant");
    }
  }
  function expand(open) {
    if (open && !list.childElementCount) return;
    highlight(null);
    list.hidden = !open;
    input.setAttribute("aria-expanded", String(open));
    toggle.setAttribute("aria-expanded", String(open));
    if (open) list.scrollTop = 0;
  }
  function close() { expand(false); }
  function choose(option) {
    input.value = option.textContent;
    close();
    input.setSelectionRange(input.value.length, input.value.length);
  }

  toggle.addEventListener("click", event => {
    // A touch on the arrow should not summon the software keyboard.
    if (event.pointerType === "mouse") input.focus();
    expand(list.hidden);
  });
  input.addEventListener("click", () => expand(true));
  input.addEventListener("input", close);
  input.addEventListener("keydown", event => {
    if (event.isComposing || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const down = event.key === "ArrowDown";
    if ((down || event.key === "ArrowUp") && list.childElementCount) {
      event.preventDefault();
      if (event.altKey) return expand(down);
      if (list.hidden) expand(true);
      highlight(down ? active?.nextElementSibling ?? list.firstElementChild
                     : active?.previousElementSibling ?? list.lastElementChild);
    } else if (!list.hidden && event.key === "Enter" && active) {
      event.preventDefault();
      choose(active);
    } else if (!list.hidden && event.key === "Escape") {
      event.preventDefault();
      close();
    } else if (["Tab", "Enter", "ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
      close();
    }
  });
  list.addEventListener("mousedown", event => event.preventDefault());
  list.addEventListener("click", event => {
    if (event.target.parentElement === list) choose(event.target);
  });
  function dismissOutside(event) {
    if (!list.hidden && !combo.contains(event.target)) close();
  }
  document.addEventListener("pointerdown", dismissOutside);
  document.addEventListener("focusin", dismissOutside);
  window.addEventListener("hashchange", close);

  return values => {
    close();
    toggle.disabled = !values.length;
    list.replaceChildren(...values.map((value, index) => {
      const option = document.createElement("li");
      option.id = list.id + "-" + index;
      option.setAttribute("role", "option");
      option.setAttribute("aria-selected", "false");
      option.textContent = value;
      return option;
    }));
  };
}

export function mountTranslation(root) {
  const field = name => root.querySelector("#translate" + name);
  const source = field("Source");
  const language = field("Language");
  const renderLanguageHistory = mountLanguageHistory(language, field("LanguageToggle"),
                                                     field("LanguageHistory"));
  const style = field("Style");
  const start = field("Start");
  const copy = field("Copy");
  const result = field("Result");
  const resultLabel = field("ResultLabel");
  const confirmed = field("Confirmed");
  const provisional = field("Provisional");
  const progress = field("Progress");
  const status = field("Status");
  const warning = field("Warning");
  const spinner = field("Spinner");
  const inputError = field("InputError");
  const blockBytes = field("BlockBytes");
  let controller, stoppedOutput;
  let sourceRevision = 0, originalSource;
  let recentLanguages = readLanguageHistory([]);
  if (recentLanguages.length) language.value = recentLanguages[0];
  renderLanguageHistory(recentLanguages);
  try {
    const lastStyle = localStorage.getItem(LAST_STYLE_KEY);
    if (Array.from(style.options).some(option => option.value === lastStyle))
      style.value = lastStyle;
  } catch {
    // The default style remains usable when storage is blocked.
  }

  function resetLanguageHistory() {
    if (recentLanguages.includes(language.value)) language.value = language.defaultValue;
    recentLanguages = [];
    renderLanguageHistory(recentLanguages);
  }
  window.addEventListener("vulformer-language-history-cleared", resetLanguageHistory);
  window.addEventListener("storage", event => {
    if ((event.key === LANGUAGE_HISTORY_KEY || event.key === null) && event.newValue === null)
      resetLanguageHistory();
  });

  function readLanguageHistory(previous) {
    try {
      const stored = JSON.parse(localStorage.getItem(LANGUAGE_HISTORY_KEY));
      if (Array.isArray(stored))
        return stored.filter(value => typeof value === "string" && value.trim())
          .slice(0, LANGUAGE_HISTORY_LIMIT);
    } catch {
      // The history for this page remains available when storage is blocked.
    }
    return previous;
  }

  function rememberPreferences(destination, translationStyle) {
    recentLanguages = [destination, ...readLanguageHistory(recentLanguages)
      .filter(value => value.toLowerCase() !== destination.toLowerCase())]
      .slice(0, LANGUAGE_HISTORY_LIMIT);
    renderLanguageHistory(recentLanguages);
    try {
      localStorage.setItem(LANGUAGE_HISTORY_KEY, JSON.stringify(recentLanguages));
      localStorage.setItem(LAST_STYLE_KEY, translationStyle);
    } catch {
      // An unavailable browser store does not prevent translation.
    }
  }
  // Hidden layout metrics cannot tell us whether the reader wanted to follow.
  // Retain that intent across background tabs and hidden application views.
  let following = true, expectedScroll = 0;
  function catchUp() {
    if (!following || document.hidden || !result.getClientRects().length) return;
    result.scrollTop = result.scrollHeight;
    expectedScroll = result.scrollTop;
  }
  function followOutput(update) {
    update();
    catchUp();
  }
  result.addEventListener("scroll", () => {
    if (document.hidden || !result.getClientRects().length ||
        result.scrollTop === expectedScroll) return;
    following = result.scrollHeight - result.scrollTop - result.clientHeight <= 2;
    expectedScroll = result.scrollTop;
  });
  document.addEventListener("visibilitychange", catchUp);
  window.addEventListener("pageshow", catchUp);
  // Hash listeners can run before the shell unhides Translate. Resize also
  // covers the first layout after a hidden view or browser tab becomes visible.
  window.addEventListener("hashchange", () => requestAnimationFrame(catchUp));
  new ResizeObserver(catchUp).observe(result);

  function showInputError(message = "") {
    inputError.textContent = message;
    inputError.hidden = !message;
  }

  function setSource(text) {
    source.value = text;
    // The textarea normalizes CRLF. Keep the exact imported text until edited.
    originalSource = source.value === text ? undefined : text;
  }

  function resetCopyFeedback() {
    syncIcon(copy, "copy", false);
    const label = "Copy " + resultLabel.textContent.toLowerCase();
    copy.setAttribute("aria-label", label);
    copy.title = label;
  }

  function updateCopy() {
    copy.disabled = !confirmed.firstChild && !provisional.firstChild;
  }

  function updateControls() {
    const busy = Boolean(controller);
    const explaining = style.value === "explain";
    source.readOnly = busy;
    start.type = busy ? "button" : "submit";
    start.textContent = busy ? "Stop" : explaining ? "Explain" : "Translate";
    start.disabled = busy && controller.signal.aborted;
    spinner.hidden = !busy;
    if (!busy && !confirmed.firstChild && !provisional.firstChild) {
      resultLabel.textContent = explaining ? "Explanation" : "Translation";
      resetCopyFeedback();
    }
  }

  style.addEventListener("change", () => { if (!controller) updateControls(); });
  updateControls();
  blockBytes.value = String(DEFAULT_BLOCK_BYTES);
  source.addEventListener("input", () => {
    ++sourceRevision;
    originalSource = undefined;
    showInputError();
  });
  source.addEventListener("dragover", event => {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = controller ? "none" : "copy";
  });
  source.addEventListener("drop", async event => {
    const files = event.dataTransfer.files;
    if (!files.length) return;
    event.preventDefault();
    if (controller) return;
    const revision = ++sourceRevision;
    if (files.length !== 1) {
      showInputError("Drop one text file at a time.");
      return;
    }
    showInputError();
    try {
      const text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true })
        .decode(await files[0].arrayBuffer());
      if (revision === sourceRevision) setSource(text);
    } catch {
      if (revision === sourceRevision) showInputError("Could not read the dropped file as UTF-8 text.");
    }
  });

  root.querySelector("form").addEventListener("submit", async event => {
    event.preventDefault();
    if (controller) return;
    const text = originalSource ?? source.value;
    const destination = language.value.trim();
    const translationStyle = style.value;
    const explaining = translationStyle === "explain";
    const outputKind = explaining ? "Explanation" : "Translation";
    const limit = blockBytes.valueAsNumber;
    if (!text.trim() || !destination) {
      showInputError("Enter source text and a destination language.");
      return;
    }
    showInputError();
    if (explaining) {
      const size = utf8Bytes(text);
      if (size > limit) {
        showErrorDialog("Text is too long for Explain",
          `The source is ${size} UTF-8 bytes. Explain accepts one block of at most ${limit} bytes.`);
        return;
      }
    }
    let ranges;
    try {
      ranges = splitTranslationBlocks(text, limit);
    } catch (error) {
      showInputError(error.message);
      return;
    }

    rememberPreferences(destination, translationStyle);
    controller = new AbortController();
    // A file read begun before this run must not replace its displayed source.
    ++sourceRevision;
    const { signal } = controller;
    const showProgress = completed => {
      progress.textContent = `${completed} / ${ranges.length} blocks complete · ${destination}`;
    };
    following = true;
    confirmed.textContent = "";
    provisional.textContent = "";
    resultLabel.textContent = outputKind;
    resetCopyFeedback();
    catchUp();
    showProgress(0);
    updateCopy();
    warning.textContent = "";
    status.textContent = "Connecting…";
    updateControls();
    let phaseText = "";
    const onPrefill = prefilling => {
      if (!signal.aborted)
        status.textContent = prefilling
          ? phaseText.replace(/Translating|Explaining/, "$& (prefilling)") : phaseText;
    };
    try {
      const binding = await withIdleRetry(signal, fetchModelInfo, () => {
        status.textContent = "No server response for 30 seconds. Reconnecting…";
      });
      signal.throwIfAborted();
      await runTranslation({
        source: text, language: destination, style: translationStyle, ranges
      }, {
        binding, signal, onPrefill,
        onPhase(phase, index, attempt) {
          const action = { summary: "Summarizing", translation: "Translating",
            glossary: "Updating glossary", explanation: "Explaining" }[phase];
          phaseText = `Block ${index + 1} / ${ranges.length} · ${action}`
            + (attempt > 1 ? ` · attempt ${attempt}` : "");
          status.textContent = phaseText;
        },
        onDelta(text) {
          followOutput(() => {
            provisional.textContent = text && confirmed.firstChild ? "\n\n" + text : text;
          });
          updateCopy();
        },
        onWarning(message) {
          // A previous block's cleanup can outlive the run.
          if (controller?.signal === signal && !signal.aborted) warning.textContent = message;
        },
        onBlock(text, completed) {
          followOutput(() => {
            const separator = completed > 1 ? "\n\n" : "";
            confirmed.append(document.createTextNode(separator + text));
            provisional.textContent = "";
          });
          updateCopy();
          showProgress(completed);
        }
      });
      signal.throwIfAborted();
      status.textContent = outputKind + " complete.";
    } catch (error) {
      status.textContent = signal.aborted ? outputKind + " stopped." :
        phaseText ? `${phaseText}: ${error.message}` : error.message;
      if (!signal.aborted) showCapacityError(error);
    } finally {
      followOutput(() => {
        provisional.textContent = "";
        if (stoppedOutput) {
          confirmed.textContent = stoppedOutput.confirmed;
          provisional.textContent = stoppedOutput.provisional;
        }
      });
      stoppedOutput = undefined;
      controller = undefined;
      updateCopy();
      updateControls();
    }
  });

  function stopTranslation() {
    if (!controller || controller.signal.aborted) return;
    // Preserve exactly the text the reader saw when they requested Stop.
    stoppedOutput = {
      confirmed: confirmed.textContent,
      provisional: provisional.textContent
    };
    controller.abort();
    status.textContent = "Stopping…";
    updateControls();
  }
  start.addEventListener("click", event => {
    if (!controller) return;
    event.preventDefault();
    stopTranslation();
  });
  copy.addEventListener("click", async () => {
    try {
      await copyText(result.textContent);
      syncIcon(copy, "check", false);
      copy.setAttribute("aria-label", "Copied");
      copy.title = "Copied";
      if (!controller) status.textContent = resultLabel.textContent + " copied.";
    } catch {
      copy.setAttribute("aria-label", "Copy failed");
      copy.title = "Copy failed";
      warning.textContent = "Could not copy the result.";
    }
  });
}
