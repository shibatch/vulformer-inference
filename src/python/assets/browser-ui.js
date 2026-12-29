export function newLocalId() {
  return globalThis.crypto?.randomUUID
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function copyWithSelection(text) {
  const input = document.createElement("textarea");
  input.value = text;
  input.readOnly = true;
  input.style.position = "fixed";
  input.style.opacity = "0";
  document.body.append(input);
  input.select();
  try {
    return document.execCommand("copy");
  } finally {
    input.remove();
  }
}

export async function copyText(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch {
      // Fall back to selection for an insecure origin or denied clipboard.
    }
  }
  if (!copyWithSelection(text)) throw new Error("Copy failed");
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Make a terminal capacity rejection visible even when its inline message is off-screen.
export function showCapacityError(error) {
  const title = error.code === "ADMISSION_BUSY" ? "Service busy" :
    error.code === "EXECUTION_SLOTS_EXHAUSTED" ? "Insufficient execution memory" :
    error.code === "CAPACITY_EXCEEDED" ? "Capacity exceeded" : "";
  if (!title) return;

  showErrorDialog(title, error.message);
}

export function showErrorDialog(title, message) {
  const dialog = document.getElementById("errorDialog");
  document.getElementById("errorTitle").textContent = title;
  document.getElementById("errorMessage").textContent = message;
  if (!dialog.open) dialog.showModal();
}

const SVG_NS = "http://www.w3.org/2000/svg";

const INLINE_ICONS = {
  search: [
    ["path", { d: "m21 21-4.34-4.34" }],
    ["circle", { cx: "11", cy: "11", r: "8" }]
  ],
  plus: [
    ["path", { d: "M5 12h14" }],
    ["path", { d: "M12 5v14" }]
  ],
  runWindow: [
    ["rect", { x: "3", y: "4", width: "18", height: "16", rx: "2" }],
    ["path", { d: "M3 8h18m-11 3 5 3-5 3z" }]
  ],
  compact: [
    ["path", { d: "M4 12h6m-3-3 3 3-3 3m13-3h-6m3-3-3 3 3 3" }]
  ],
  panelLeftClose: [
    ["rect", { width: "18", height: "18", x: "3", y: "3", rx: "2" }],
    ["path", { d: "M9 3v18" }],
    ["path", { d: "m16 15-3-3 3-3" }]
  ],
  panelLeftOpen: [
    ["rect", { width: "18", height: "18", x: "3", y: "3", rx: "2" }],
    ["path", { d: "M9 3v18" }],
    ["path", { d: "m14 9 3 3-3 3" }]
  ],
  settings: [
    [
      "path",
      {
        d: "M9.671 4.136a2.34 2.34 0 0 1 4.659 0 2.34 2.34 0 0 0 3.319 1.915 2.34 2.34 0 0 1 2.33 4.033 2.34 2.34 0 0 0 0 3.831 2.34 2.34 0 0 1-2.33 4.033 2.34 2.34 0 0 0-3.319 1.915 2.34 2.34 0 0 1-4.659 0 2.34 2.34 0 0 0-3.32-1.915 2.34 2.34 0 0 1-2.33-4.033 2.34 2.34 0 0 0 0-3.831A2.34 2.34 0 0 1 6.35 6.051a2.34 2.34 0 0 0 3.319-1.915"
      }
    ],
    ["circle", { cx: "12", cy: "12", r: "3" }]
  ],
  ellipsis: [
    ["circle", { cx: "12", cy: "12", r: "1" }],
    ["circle", { cx: "19", cy: "12", r: "1" }],
    ["circle", { cx: "5", cy: "12", r: "1" }]
  ],
  pencil: [
    [
      "path",
      {
        d: "M21.174 6.812a1 1 0 0 0-3.986-3.987L3.842 16.174a2 2 0 0 0-.5.83l-1.321 4.352a.5.5 0 0 0 .623.622l4.353-1.32a2 2 0 0 0 .83-.497z"
      }
    ],
    ["path", { d: "m15 5 4 4" }]
  ],
  download: [
    ["path", { d: "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" }],
    ["path", { d: "m7 10 5 5 5-5" }],
    ["path", { d: "M12 15V3" }]
  ],
  trash2: [
    ["path", { d: "M10 11v6" }],
    ["path", { d: "M14 11v6" }],
    ["path", { d: "M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" }],
    ["path", { d: "M3 6h18" }],
    ["path", { d: "M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" }]
  ],
  copy: [
    ["rect", { width: "14", height: "14", x: "8", y: "8", rx: "2" }],
    ["path", { d: "M4 16H3a2 2 0 0 1-2-2V3a2 2 0 0 1 2-2h11a2 2 0 0 1 2 2v1" }]
  ],
  regenerate: [
    ["path", { d: "M3 12a9 9 0 1 0 3-6.7" }],
    ["path", { d: "M3 3v6h6" }]
  ],
  check: [
    ["path", { d: "m4 12 5 5L20 6" }]
  ]
};

export function syncIcon(button, icon, showText = true, label = "") {
  if (!(button instanceof HTMLButtonElement)) return;

  const cleanupNodes = [...button.childNodes].filter((node) => {
    if (node.nodeType === Node.TEXT_NODE) return true;
    if (node.nodeType !== Node.ELEMENT_NODE) return false;
    const element = node;
    return !element.classList.contains("icon") && !element.classList.contains("button-label");
  });
  for (const node of cleanupNodes) {
    node.remove();
  }

  const iconNode = button.querySelector(".icon") || createIconHost();
  const iconKey = typeof icon === "string" ? icon : "";
  const iconSpec = INLINE_ICONS[iconKey];
  if (iconSpec) {
    if (iconNode.dataset.iconKey !== iconKey) {
      iconNode.dataset.iconKey = iconKey;
      iconNode.replaceChildren(createSvg(iconSpec));
    }
  } else {
    iconNode.replaceChildren();
    delete iconNode.dataset.iconKey;
  }

  if (!button.contains(iconNode)) {
    button.append(iconNode);
  }

  let labelNode = button.querySelector(".button-label");
  if (showText) {
    if (!labelNode) {
      labelNode = document.createElement("span");
      labelNode.className = "button-label";
      button.append(labelNode);
    }
    labelNode.textContent = label;
    button.classList.remove("icon-only");
    labelNode.hidden = false;
  } else {
    if (labelNode) {
      labelNode.hidden = true;
    }
    button.classList.add("icon-only");
  }
  const firstElement = button.querySelector(".icon");
  if (firstElement && labelNode) {
    button.insertBefore(firstElement, labelNode);
  }
}

function createIconHost() {
  const icon = document.createElement("span");
  icon.className = "icon";
  icon.setAttribute("aria-hidden", "true");
  return icon;
}

function createSvg(spec) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("width", "1rem");
  svg.setAttribute("height", "1rem");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  for (const [tagName, attrs] of spec) {
    const node = document.createElementNS(SVG_NS, tagName);
    for (const [name, value] of Object.entries(attrs)) {
      node.setAttribute(name, String(value));
    }
    svg.append(node);
  }
  return svg;
}

// Both the Chat prompt and the Run console grow when their separator moves up.
export function attachVerticalResize(handle, target, container, boundsFor) {
  let pointer = null;
  const height = () => target.getBoundingClientRect().height;

  function updateRange(bounds = boundsFor()) {
    handle.setAttribute("aria-valuemin", String(bounds.minimum));
    handle.setAttribute("aria-valuemax", String(bounds.maximum));
    handle.setAttribute("aria-valuenow", String(Math.round(height())));
  }

  function setHeight(value, bounds = boundsFor()) {
    const size = Math.min(bounds.maximum, Math.max(bounds.minimum, value));
    target.style.height = `${Math.round(size)}px`;
    updateRange(bounds);
  }

  handle.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0) return;
    event.preventDefault();
    pointer = { id: event.pointerId, startY: event.clientY, height: height() };
    handle.classList.add("is-resizing");
    handle.setPointerCapture(event.pointerId);
  });
  handle.addEventListener("pointermove", event => {
    if (event.pointerId === pointer?.id)
      setHeight(pointer.height + pointer.startY - event.clientY);
  });
  function finish(event) {
    if (event.pointerId !== pointer?.id) return;
    pointer = null;
    handle.classList.remove("is-resizing");
    if (handle.hasPointerCapture(event.pointerId)) handle.releasePointerCapture(event.pointerId);
  }
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"])
    handle.addEventListener(type, finish);

  handle.addEventListener("keydown", event => {
    const bounds = boundsFor();
    const current = height();
    const targets = {
      ArrowUp: current + 16,
      ArrowDown: current - 16,
      Home: bounds.minimum,
      End: bounds.maximum
    };
    if (!Object.hasOwn(targets, event.key)) return;
    event.preventDefault();
    setHeight(targets[event.key], bounds);
  });
  new ResizeObserver(() => {
    if (target.style.height) setHeight(parseFloat(target.style.height));
    else updateRange();
  }).observe(container);
}
