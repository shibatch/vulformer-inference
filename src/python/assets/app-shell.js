import { mountTranslation } from "./translation-view.js";

// The shell controls presentation. Each view retains its own runtime state.
export function initializeViewNavigation({ mountChat, onModelChange, onChatReturn }) {
  const navigation = document.getElementById("viewNavigation");

  const shell = document.getElementById("app-shell");
  const chat = document.getElementById("workspace");
  const status = document.getElementById("statusPanel");
  const chatLink = document.getElementById("openChatView");
  const translation = { name: "translate", link: document.getElementById("openTranslateView"),
    panel: document.getElementById("translatePanel"), mount: mountTranslation };
  const statusLink = document.getElementById("openStatusView");
  const models = document.getElementById("modelsPanel");
  let modelsReady;
  let shownChat = false;
  function showModels() {
    modelsReady ??= import("./models-view.js").then(module => module.mountModels(models, onModelChange));
    void modelsReady.then(refresh => refresh()).catch(() => {
      modelsReady = null;
      document.getElementById("modelCurrent").textContent = "The model catalog could not be opened.";
    });
  }
  const views = [
    { name: "chat", link: chatLink, mount: mountChat },
    translation,
    { name: "models", link: document.getElementById("openModelsView"), panel: models },
    { name: "status", link: statusLink, panel: status }
  ];
  let loading = false;
  let statusRoot;
  let mountStatus;
  let detachStatus;

  function attachStatus() {
    if (!statusRoot || detachStatus) return;
    detachStatus = mountStatus(statusRoot, { isVisible: () => !status.hidden });
  }

  async function loadStatus() {
    if (loading || statusRoot) return;
    loading = true;
    const notice = document.createElement("p");
    notice.className = "view-notice";
    notice.setAttribute("role", "status");
    notice.textContent = "Loading Status…";
    status.replaceChildren(notice);
    const style = document.createElement("link");
    style.rel = "stylesheet";
    style.href = "/status.css";
    const styleReady = new Promise((resolve, reject) => {
      style.addEventListener("load", resolve, { once: true });
      style.addEventListener("error", reject, { once: true });
    });
    document.head.append(style);
    try {
      const [response, component] = await Promise.all([
        fetch("/status", { signal: AbortSignal.timeout(10_000) }),
        import("/status.js"),
        styleReady,
      ]);
      if (!response.ok) throw new Error("Status view is unavailable");
      // The manifest-verified standalone page owns the Status markup.
      const markup = new DOMParser().parseFromString(await response.text(), "text/html");
      const root = markup.querySelector("main#status");
      if (!root) throw new Error("Status page is missing its view");
      statusRoot = document.importNode(root, true);
      mountStatus = component.mountStatus;
      status.replaceChildren(statusRoot);
      attachStatus();
    } catch {
      style.remove();
      notice.textContent = "Status could not be loaded.";
      const retry = document.createElement("button");
      retry.type = "button";
      retry.textContent = "Retry";
      retry.addEventListener("click", loadStatus, { once: true });
      status.replaceChildren(notice, retry);
    } finally {
      loading = false;
    }
  }

  function selectView() {
    const oldTranslationHash = ["#view-translate-multi", "#view-file-translate"].includes(location.hash);
    const current = oldTranslationHash
      ? translation : views.find(view => view.link.hash === location.hash) ?? views[0];
    shell.dataset.view = current.name;
    chat.inert = current.name !== "chat";
    for (const view of views) {
      const selected = view === current;
      if (selected) view.link.setAttribute("aria-current", "page");
      else view.link.removeAttribute("aria-current");
      if (view.panel) view.panel.hidden = !selected;
      if (selected && view.mount) {
        view.mount(view.panel);
        view.mount = undefined;
      }
    }
    if (current.name === "models") showModels();
    if (current.name === "status") void loadStatus();
    if (current.name === "chat") {
      if (shownChat) onChatReturn();
      shownChat = true;
    }
  }

  navigation.hidden = false;
  window.addEventListener("hashchange", selectView);
  window.addEventListener("pagehide", () => {
    detachStatus?.();
    detachStatus = undefined;
  });
  window.addEventListener("pageshow", event => {
    if (event.persisted) attachStatus();
  });
  selectView();
}
