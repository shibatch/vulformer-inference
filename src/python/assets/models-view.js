// The server owns availability and switching. Browser storage contains only
// load preferences for a verified package, never paths or live capabilities.
const root = "/vulformer/v1/";
const preference = id => "vulformer.modelSettings.v1." + id;
const $ = id => document.getElementById(id);
const size = bytes => bytes >= 2 ** 30 ? (bytes / 2 ** 30).toFixed(2) + " GiB"
  : (bytes / 2 ** 20).toFixed(1) + " MiB";
const summary = row => [row.architecture, row.format, row.quantization,
  row.layers ? row.layers + " layers" : "", size(row.size_bytes)].filter(Boolean).join(" · ");

async function control(resource, body) {
  const response = await fetch(root + resource, {
    cache: "no-store", mode: "same-origin", redirect: "error",
    signal: AbortSignal.timeout(15000),
    ...(body ? { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body) } : {})
  });
  const data = await response.json();
  if (!response.ok) {
    const message = data.error?.message || "The local Worker is unavailable.";
    if (data.error?.code === "UNSUPPORTED_MODEL") throw new Error("Unsupported model. " + message);
    if (data.error?.code === "MODEL_INVALID") throw new Error("Invalid model. " + message);
    throw new Error(message);
  }
  return data;
}

function saved(id) {
  try {
    const value = JSON.parse(localStorage.getItem(preference(id)));
    if (value?.package_id === id) return value;
  } catch { /* Storage may be unavailable. The form still works. */ }
  return {};
}

function remember(value) {
  try {
    localStorage.setItem(preference(value.package_id), JSON.stringify(value));
  } catch {
    $("modelPreferenceNote").textContent = "This browser could not save the settings.";
  }
}

function describe(state) {
  switch (state.phase) {
    case "verifying": return "Verifying files for " + state.target + "…";
    case "draining": return "Waiting for accepted requests to finish…";
    case "releasing": return "Releasing model resources…";
    case "initializing": return "Initializing " + state.target + "…";
    default:
      if (state.state === "serving") return "Ready · Local Worker " + state.worker_id;
      if (state.state === "load_failed") return "Load failed. Change the settings or choose another model.";
      return "Select a local model to start.";
  }
}

export function mountModels(panel, onChange) {
  const form = $("modelSettings");
  const filter = $("modelFilter");
  const load = $("modelLoad");
  const unload = $("modelUnload");
  const scan = $("modelRescan");
  const field = name => form.elements.namedItem(name);
  const problem = $("modelProblem");
  const details = $("modelMetadata");
  const companionStatus = $("modelCompanionStatus");
  const companionChecks = new Map();
  let state;
  let catalog;
  let lastScan = 0;
  let choice;
  let selected;
  let scheduled;
  let pending;
  let busy = false;
  let refreshInProgress = false;
  let actionRevision = 0;
  let newScan = true;
  let actionError = "";

  function report(text) {
    problem.textContent = text || "";
    problem.hidden = !text;
  }

  function updateButtons() {
    const locked = busy || pending || !state || state.phase !== "idle";
    const checks = [...companionChecks].filter(([role]) => !field(role + "_id").disabled);
    const failure = checks.find(([, check]) => check.error)?.[1].error;
    companionStatus.hidden = !checks.length;
    companionStatus.toggleAttribute("data-error", Boolean(failure));
    companionStatus.textContent = failure || (checks.length ? "Checking companion…" : "");
    load.disabled = Boolean(locked || !selected || checks.length);
    load.textContent = selected?.package_id && state?.model?.base_id === selected.package_id
      ? "Reload" : state?.model ? "Switch model" : "Load";
    unload.disabled = locked || state?.state !== "serving";
    scan.disabled = busy || !catalog || catalog.scanning;
  }

  function controls() {
    const image = selected?.role === "image";
    const cpu = field("device").value.trim() === "cpu";
    field("task").disabled = image;
    field("max_vram_mib").disabled = image || cpu;
    $("modelTextSettings").hidden = image;
    $("modelTextSettings").disabled = image;
    const numerical = ["embedding", "reranking"].includes(field("task").value);
    for (const name of ["assistant_id", "projector_id", "mtp_draft_tokens", "reasoning", "max_tokens"])
      field(name).disabled = numerical;
    for (const name of ["gpu_admission", "mtp_device"]) field(name).disabled = cpu || numerical;
    updateButtons();
  }

  // Do not inspect unrelated files to classify companions. Selecting one
  // uses the same header check as choosing a base model.
  function companions(role, savedId, currentId) {
    const select = field(role + "_id");
    const options = [new Option("None", "")];
    const unchecked = document.createElement("optgroup");
    unchecked.label = "Unchecked files";
    let restored;
    for (const file of catalog.files) {
      if (file.file_id === selected.file_id) continue;
      if (file.role === role || file.file_id === currentId) options.push(new Option(file.name, file.file_id));
      else if (!file.role) unchecked.append(new Option(file.name, file.file_id));
      else continue;
      if (savedId && (file.package_id || file.last_package_id) === savedId) restored = file;
    }
    if (unchecked.childElementCount) options.push(unchecked);
    select.replaceChildren(...options);
    if (currentId) select.value = currentId;
    else if (restored) {
      select.value = restored.file_id;
      // A saved companion is part of the selected assignment. An ID from
      // before a rescan is only a hint until its files have been checked.
      if (!restored.package_id) void checkCompanion(select, role, savedId);
    }
  }

  function populate(value) {
    if (!selected) return;
    companionChecks.clear();
    form.reset();
    for (const [name, setting] of Object.entries(value.settings || {})) {
      const control = field(name);
      if (control && setting !== null) control.value = setting;
    }
    companions("assistant", value.assistant_id);
    companions("projector", value.projector_id);
    if (selected.role === "image") field("task").value = "image-generation";
    controls();
  }

  function showDevices(devices) {
    const buttons = [];
    const options = [];
    for (const device of devices.choices) {
      options.push(new Option(device.name, device.id));
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = device.id === "cpu" ? "CPU" : device.id + " · " + device.name;
      button.addEventListener("click", () => {
        const ids = new Set(field("device").value.split(",").map(s => s.trim()).filter(Boolean));
        if (device.id === "cpu") ids.clear();
        else ids.delete("cpu");
        if (ids.has(device.id)) ids.delete(device.id);
        else ids.add(device.id);
        field("device").value = [...ids].join(",");
        controls();
      });
      buttons.push(button);
    }
    $("modelDeviceChoices").replaceChildren(...buttons);
    $("modelDevices").replaceChildren(...options);
    $("modelDeviceProblem").hidden = !devices.error;
    $("modelDeviceProblem").textContent = devices.error || "";
  }

  function markChoice() {
    for (const item of $("modelList").querySelectorAll("button"))
      item.setAttribute("aria-pressed", String(item.value === choice?.file_id));
  }

  // Selection is explicit. Search, polling and rescan may redraw the list
  // without opening even the first file. Ignore late replies, including
  // A → B → A, once a different click owns the details pane.
  async function choose(row) {
    if (row && selected?.file_id === row.file_id) return;
    const request = choice = row && { file_id: row.file_id };
    selected = null;
    companionChecks.clear();
    form.hidden = true;
    $("modelSelection").textContent = row?.name || "Choose a model";
    details.toggleAttribute("data-error", false);
    details.textContent = row ? "Checking model support…"
      : "Select a file to check support and view its details.";
    markChoice();
    updateButtons();
    if (!row) return;
    try {
      const { file, devices } = await control("models/inspect", request);
      if (choice !== request) return;
      if (file.file_id !== row.file_id) throw new Error("The model selection changed.");
      const current = catalog.files.find(item => item.file_id === row.file_id);
      Object.assign(current, file);
      if (file.role === "assistant" || file.role === "projector") {
        const name = file.role === "assistant" ? "MTP assistant" : "image projector";
        details.textContent = "This file is an " + name + ". Select it in the base model’s settings.";
        return;
      }
      selected = current;
      details.textContent = summary(file) + " · Worker " + file.workers.join(", ") +
        (file.package_id ? " · ID " + file.package_id.slice(0, 10) : "");
      showDevices(devices);
      const value = file.package_id ? saved(file.package_id) : {};
      populate(value.package_id ? value : file.package_id && state?.model?.base_id === file.package_id
        ? state.model : {});
      form.hidden = false;
    } catch (error) {
      if (choice !== request) return;
      selected = null;
      details.toggleAttribute("data-error", true);
      details.textContent = error.message;
    }
    updateButtons();
  }

  function renderList() {
    const query = filter.value.trim().toLowerCase();
    const matching = catalog.files.filter(row => row.name.toLowerCase().includes(query));
    const count = matching.length + " of " + catalog.files.length + " files";
    $("modelCount").textContent = catalog.files.length ? count + (catalog.scanning ? " · Listing…" : "")
      : catalog.scanning ? "Listing local models…" : "No models found. Check the server’s --model-dir and rescan.";
    const fragment = document.createDocumentFragment();
    for (const row of matching) {
      const li = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.value = row.file_id;
      button.setAttribute("aria-pressed", String(row.file_id === choice?.file_id));
      button.textContent = row.name;
      button.addEventListener("click", () => void choose(row));
      li.append(button);
      fragment.append(li);
    }
    $("modelList").replaceChildren(fragment);
    if (choice) {
      const current = matching.find(row => row.file_id === choice.file_id);
      if (current) $("modelSelection").textContent = current.name;
      else void choose(null);
    }
  }

  function showCatalog(view) {
    const listing = catalog?.scanning;
    catalog = view;
    const compare = new Intl.Collator(undefined, { numeric: true });
    catalog.files.sort((a, b) => compare.compare(a.name, b.name));
    const issues = $("modelIssues");
    issues.hidden = !view.errors.length;
    issues.querySelector("ul").replaceChildren(...view.errors.map(message => {
      const item = document.createElement("li");
      item.textContent = message;
      return item;
    }));
    renderList();
    // A user can inspect and load the first file while discovery continues.
    // Make later companions available without resetting any form fields.
    if (selected && listing) {
      for (const role of ["assistant", "projector"])
        companions(role, null, field(role + "_id").value);
    }
    updateButtons();
  }

  async function checkCompanion(select, role, expected) {
    const id = select.value;
    if (!id) {
      companionChecks.delete(role);
      updateButtons();
      return;
    }
    const request = { file_id: id };
    companionChecks.set(role, request);
    updateButtons();
    try {
      const { file } = await control("models/inspect", request);
      if (companionChecks.get(role) !== request) return;
      if (file.file_id !== id || file.role !== role)
        throw new Error("This file is not an " + (role === "assistant" ? "MTP assistant." : "image projector."));
      if (expected && expected !== file.package_id)
        throw new Error("The saved companion changed. Choose another file or None.");
      Object.assign(catalog.files.find(item => item.file_id === id), file);
      companionChecks.delete(role);
    } catch (error) {
      if (companionChecks.get(role) !== request) return;
      request.error = error.message;
    }
    updateButtons();
  }

  function render(next) {
    const previous = state;
    state = next;
    panel.dataset.state = state.state;
    panel.dataset.busy = String(state.phase !== "idle");
    const current = state.model;
    $("modelCurrent").textContent = current?.name || state.current || "No model loaded";
    $("modelProgress").textContent = describe(state);
    $("modelEffective").textContent = current ? [
      current.device, current.task, current.threads + " threads",
      current.kv_placement && "KV " + current.kv_placement,
      current.kv_storage, current.physical_rows && current.physical_rows + " rows",
      current.max_vram_mib && current.max_vram_mib + " MiB VRAM"
    ].filter(Boolean).join(" · ") : "";
    if (pending && pending.session_id !== state.session_id) pending = null;
    if (pending && state.completed_operation_id === pending.operation_id) {
      if (!state.outcome.code && pending.load && current) {
        // Only the completed load can supply durable package IDs. Keep
        // transient directory handles out of browser storage.
        remember({ package_id: current.base_id, settings: pending.load.settings,
          assistant_id: current.assistant_id, projector_id: current.projector_id });
        if (selected?.file_id === pending.load.file_id) selected.package_id = current.base_id;
        newScan = true;
      }
      pending = null;
    } else if (pending && state.operation_id !== pending.operation_id) {
      pending = null;
    }
    const changed = previous?.session_id !== state.session_id ||
      previous?.instance_id !== state.instance_id || previous?.state !== state.state;
    report(actionError || (state.phase === "idle" && state.outcome.code ? state.outcome.reason : ""));
    if (changed) onChange(state);
    updateButtons();
  }

  async function refresh() {
    clearTimeout(scheduled);
    if (refreshInProgress || busy || (panel.hidden && !pending && (!state || state.phase === "idle"))) return;
    refreshInProgress = true;
    // A slow GET that predates an accepted POST cannot retire that operation.
    const revision = actionRevision;
    try {
      const next = await control("lifecycle");
      if (revision !== actionRevision) return;
      if (next.session_id !== state?.session_id) {
        newScan = true;
        if (choice) void choose(null);
      }
      render(next);
      if (!panel.hidden && (newScan || catalog?.scanning || Date.now() - lastScan > 10000)) {
        const view = await control("models/files");
        if (revision !== actionRevision) return;
        lastScan = Date.now();
        if (newScan || view.revision !== catalog?.revision || view.scanning !== catalog?.scanning)
          showCatalog(view);
        newScan = false;
      }
    } catch (error) {
      if (revision === actionRevision) report(error.message);
    } finally {
      refreshInProgress = false;
      if (!document.hidden && (!panel.hidden || pending || (state && state.phase !== "idle")))
        scheduled = setTimeout(refresh, pending || catalog?.scanning || state?.phase !== "idle" ? 350 : 1500);
    }
  }

  async function submit(action, body = {}) {
    if (busy) return;
    ++actionRevision;
    busy = true;
    clearTimeout(scheduled);
    actionError = "";
    updateButtons();
    try {
      const accepted = await control("models/" + action, body);
      if (action === "rescan") {
        newScan = true;
        void choose(null);
      }
      else pending = { ...accepted, load: action === "load" ? body : null };
    } catch (error) {
      actionError = error.message;
      report(actionError);
    } finally {
      busy = false;
      updateButtons();
      void refresh();
    }
  }

  filter.addEventListener("input", () => { if (catalog) renderList(); });
  field("device").addEventListener("input", controls);
  field("task").addEventListener("change", controls);
  for (const role of ["assistant", "projector"])
    field(role + "_id").addEventListener("change", event => void checkCompanion(event.target, role));
  scan.addEventListener("click", () => void submit("rescan"));
  unload.addEventListener("click", () => void submit("unload"));
  $("modelDefaults").addEventListener("click", () => {
    if (!selected) return;
    try {
      if (selected.package_id) localStorage.removeItem(preference(selected.package_id));
    } catch { /* Optional. */ }
    populate({});
  });
  form.addEventListener("submit", event => {
    event.preventDefault();
    if (!selected || load.disabled) return;
    const body = { file_id: selected.file_id, settings: {} };
    if (selected.role === "image") body.settings.task = "image-generation";
    for (const [key, raw] of new FormData(form)) {
      const value = raw.trim();
      if (!value) continue;
      if (key === "assistant_id") body.assistant_file_id = value;
      else if (key === "projector_id") body.projector_file_id = value;
      else body.settings[key] = value;
    }
    void submit("load", body);
  });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) void refresh();
    else clearTimeout(scheduled);
  });
  window.addEventListener("pagehide", () => clearTimeout(scheduled));
  return refresh;
}
