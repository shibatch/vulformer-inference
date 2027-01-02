const STATUS = "/vulformer/v1/status";
const RUNTIME_LOG = "/vulformer/v1/runtime-log";
const STATUS_INTERVAL_MS = 1000;
const THROUGHPUT_HISTORY_SECONDS = 30;
const THROUGHPUT_SERIES = ["decode", "prefill", "total"];
const NA = "N/A";
const ROW_LIMIT = 64;
const LOW_LRU_HIT_RATE_PERCENT = 90;
const integer = new Intl.NumberFormat();

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function setText(element, text) {
  if (element.textContent !== text) element.textContent = text;
}

function count(value) {
  return Number.isFinite(value) ? integer.format(value) : NA;
}

function renderChatTemplate(field, chat) {
  field("chat-template").hidden = !chat;
  if (!chat) return;
  let support = "Unknown";
  switch (chat.python_support) {
    case "available": support = "Available"; break;
    case "installed": support = "Installed (not used yet)"; break;
    case "disabled": support = "Disabled by build configuration"; break;
    case "unavailable":
      if (chat.reason === "no_compatible_interpreter") support = "Unavailable (no compatible CPython found)";
      else if (chat.reason === "worker_unavailable") support = "Unavailable (worker failed at runtime)";
      else support = "Unavailable (worker setup failed)";
      break;
    default:
      if (chat.reason === "staged_install_deferred") support = "Unknown (setup deferred)";
  }
  metrics(field("template-metrics"), [
    ["Template engine", chat.engine],
    ["Last renderer", chat.last_renderer === "python" ? "Python" : "Native"],
    ["Python support", support],
    ["Native renders", count(chat.native_renders)],
    ["Python renders", count(chat.python_renders)]
  ]);
}

function renderMtp(field, mtp) {
  const enabled = mtp?.enabled === true;
  const gpu = mtp?.projection_provider === "vulkan";
  const provider = gpu ? ["GPU", mtp.device_name].filter(Boolean).join(" · ") : "CPU";
  setText(field("mtp-provider"), enabled ? provider : mtp ? "Disabled" : NA);
  const reason = field("mtp-cpu-reason");
  reason.hidden = !enabled || !mtp.cpu_reason;
  setText(reason, enabled ? mtp.cpu_reason ?? "" : "");
  field("mtp-draft").hidden = !enabled;
  const auto = enabled && mtp.configured_draft_tokens === null;
  const decisions = field("mtp-auto-requests");
  const note = field("mtp-auto-note");
  decisions.hidden = !auto || !gpu;
  note.hidden = !auto || gpu;
  if (!enabled) return;
  setText(field("mtp-draft-setting"), auto ? "Auto" : count(mtp.configured_draft_tokens));
  if (!auto) return;
  if (!gpu) {
    setText(note, "CPU projections use the funded default draft length.");
    return;
  }
  const rows = (mtp.auto_requests ?? []).map(request => {
    const target = count(request.target_tokens);
    const previous = request.previous_target_tokens;
    return [
      `${request.identity.request} / ${request.identity.epoch}`,
      target,
      Number.isFinite(request.mean_accepted_tokens) ? request.mean_accepted_tokens.toFixed(2) : "—",
      previous == null ? "—" : `${count(previous)} → ${target}`
    ];
  });
  table(decisions, ["Request", "Draft target", "Accepted per round (last 8 tokens)", "Last decision"],
    rows, "No active drafting requests.", rows.length, rows.length);
}

function rate(value) {
  return Number.isFinite(value) ? value.toFixed(1).replace(/\.0$/, "") + " tok/s" : NA;
}

function mib(value) {
  return Number.isFinite(value) ? (value / (1024 * 1024)).toFixed(1) + " MiB" : NA;
}

function kvBytes(value) {
  return Number.isFinite(value) && value > 0 && value < 1024 ** 2
    ? `${(value / 1024).toFixed(1)} KiB` : mib(value);
}

function kvTokenLayerEntries(value) {
  return Number.isFinite(value) ? `${count(value)} KV token-layer entries`
    : "KV token-layer entries unavailable";
}

function milliseconds(ns) {
  return Number.isFinite(ns) ? (ns / 1e6).toFixed(2) + " ms" : NA;
}

function sample(group) {
  return group?.availability === "available" ? group.value : undefined;
}

function statusReason(group) {
  switch (group?.availability) {
    case "not_supported": return "Unsupported by this runtime";
    case "not_applicable": return "Not enabled for this service";
    case "temporarily_unavailable": return "Temporarily unavailable";
    default: return NA;
  }
}

function metrics(target, rows) {
  target.replaceChildren(...rows.map(([label, value, className]) => {
    const row = node("div", undefined, className);
    row.append(node("dt", label), node("dd", value));
    return row;
  }));
}

function renderCohortRows(target, groups = [], reservedRows = 0, maintenanceDrains = []) {
  if (!groups.length && !reservedRows) {
    setText(target, "-");
    return;
  }
  const role = kind => kind === "decode" ? "Decode" : "Prefill";
  const labels = groups.map((members, index) =>
    `Cohort ${index + 1}, ${members.map(({ rows, kind }) => `${role(kind)} ${count(rows)}`).join(", ")}${maintenanceDrains[index] ? ", maintenance drain" : ""}`
  );
  if (reservedRows) labels.push(`CPU attention return, ${count(reservedRows)} reserved rows`);
  const label = labels.join(". ");
  if (target.firstElementChild?.getAttribute("aria-label") === label) return;
  const composition = node("span");
  composition.setAttribute("role", "img");
  composition.setAttribute("aria-label", label);
  groups.forEach((members, groupIndex) => {
    if (groupIndex) composition.append(" | ");
    members.forEach(({ rows, kind }, memberIndex) => {
      if (memberIndex) composition.append(":");
      const value = node("span", count(rows));
      value.dataset.kind = kind;
      value.title = role(kind);
      composition.append(value);
    });
    if (maintenanceDrains[groupIndex]) composition.append("*");
  });
  if (reservedRows) {
    const value = node("span", `+${count(reservedRows)}`);
    value.dataset.kind = "cpu-attention-return";
    value.title = "CPU attention return reservation";
    composition.append(value);
  }
  target.replaceChildren(composition);
}

function table(target, headers, rows, empty, availableRows = rows.length, limit = ROW_LIMIT) {
  if (!rows.length) {
    target.replaceChildren(node("p", empty, "status-note"));
    return;
  }
  const value = node("table");
  const head = value.createTHead().insertRow();
  for (const heading of headers) {
    const column = node("th", heading);
    column.scope = "col";
    head.append(column);
  }
  const body = value.createTBody();
  for (const row of rows.slice(0, limit)) {
    const line = body.insertRow();
    for (const cell of row) {
      const target = line.insertCell();
      if (cell instanceof Node) target.append(cell);
      else target.textContent = cell;
    }
  }
  target.replaceChildren(value);
  if (availableRows > limit) {
    target.append(node("p", `Showing ${count(limit)} of ${count(availableRows)} rows.`, "status-note"));
  }
}

// Change only the cells whose current measurements differ.
function updateRequestRow(line, row) {
  let phase = row.phase === "pending" ? "queued" : row.phase;
  if (phase === "executing") {
    phase = row.chunks[0]?.kind ??
      (row.prefilled_tokens < row.prompt_tokens ? "prefill" : "decode");
  }
  // Deferred completion can cover a whole GPU span, CPU attention's pre/return
  // pipeline, or an already-ready result. Missing metadata is unspecified,
  // including an older server; it is never evidence of CPU attention.
  const completionLabels = {
    gpu: "GPU work",
    cpu_attention: "CPU attention pipeline", gpu_return: "GPU return",
    result_handoff: "Result handoff", backend: "Backend completion",
  };
  const completionWaits = [...new Set(row.chunks
    .filter(chunk => chunk.waiting_for_attention)
    .map(chunk => completionLabels[chunk.attention_return_ready ? "result_handoff" : chunk.completion_wait]
      ?? completionLabels.backend))];
  const values = [
    `${row.identity.request} / ${row.identity.epoch}`, phase.replaceAll("_", " "),
    `${count(row.prefilled_tokens)} / ${count(row.prompt_tokens)}`, count(row.generated_tokens),
    [row.cancel_requested && "cancellation",
     row.waiting_for_kv_capacity && "KV capacity",
     row.waiting_for_active_gpu_kv && "Active CPU KV",
     row.progress_blocked && "result consumer",
     ...completionWaits,
     row.chunks.some(chunk => chunk.waiting_for_placement) && "placement",
    ].filter(Boolean).join(", ") || "—",
  ];
  values.forEach((value, index) => {
    const cell = line.cells[index] ?? line.insertCell();
    setText(cell, value);
    if (cell.title !== value) cell.title = value;
  });
}

// Keep surviving request rows in place as counters change and new requests arrive.
function mountActiveRequests(body, note) {
  const displayed = new Map();
  body.replaceChildren();
  const visibleRows = 10;
  const scroll = body.closest(".table-scroll");
  scroll.style.setProperty("--visible-request-rows", visibleRows);
  return (state, {
    empty = "No active requests.", maintenancePaused = false
  } = {}) => {
    const requests = new Map();
    for (const row of state?.requests ?? []) {
      if (row.phase !== "result_waiting" && row.phase !== "cancelled")
        requests.set(`${row.identity.request}/${row.identity.epoch}`, row);
    }
    const available = requests.size + (state
      ? Math.max(0, state.request_records - state.requests.length) : 0);
    let follow = false;
    for (const identity of requests.keys()) {
      if (!displayed.has(identity)) {
        follow = displayed.size === 0 ||
          scroll.scrollHeight - scroll.clientHeight - scroll.scrollTop <= 1;
        break;
      }
    }
    for (const [identity, line] of displayed) {
      const row = requests.get(identity);
      if (row) {
        updateRequestRow(line, row);
        requests.delete(identity);
      } else {
        line.remove();
        displayed.delete(identity);
      }
    }
    for (const [identity, row] of requests) {
      const line = body.insertRow(displayed.size);
      updateRequestRow(line, row);
      displayed.set(identity, line);
    }
    const rowCount = Math.max(visibleRows, displayed.size);
    while (body.rows.length > rowCount) body.deleteRow(-1);
    while (body.rows.length < rowCount) {
      const blank = body.insertRow();
      blank.setAttribute("aria-hidden", "true");
      const cell = blank.insertCell();
      cell.colSpan = 5;
      cell.textContent = "\u00a0";
    }
    const message = maintenancePaused ? "KV maintenance"
      : !displayed.size ? empty : available > displayed.size
        ? `Showing ${count(displayed.size)} of ${count(available)} rows.` : "";
    setText(note, message);
    if (follow) scroll.scrollTop = scroll.scrollHeight;
  };
}

// The server serializes IDs and sequences as decimal strings to preserve their
// full range through the browser. A one-in-flight stream also rejects a late
// same-epoch revision, and a recently retired epoch cannot become current.
export function acceptsPublication(previous, incoming, retired = new Set()) {
  const revision = incoming?.publication;
  if (typeof revision?.epoch !== "string" ||
      typeof revision?.sequence !== "string" || !/^[0-9]+$/.test(revision.sequence)) return false;
  const prior = previous?.publication;
  if (!prior) return true;
  return revision.epoch === prior.epoch
    ? BigInt(revision.sequence) > BigInt(prior.sequence)
    : !retired.has(revision.epoch);
}

export function throughputRates(current) {
  const rates = current?.rates;
  if (!THROUGHPUT_SERIES.every(key => Number.isFinite(rates?.[key]) && rates[key] >= 0))
    return {};
  return { decode: rates.decode, prefill: rates.prefill, total: rates.total };
}

function drawThroughput(canvas, values, samples) {
  const { width, height } = canvas.getBoundingClientRect();
  const ctx = canvas.getContext("2d");
  if (!ctx || width < 80 || height < 50) return;
  const scale = window.devicePixelRatio || 1;
  const pixelsWide = Math.round(width * scale);
  const pixelsHigh = Math.round(height * scale);
  if (canvas.width !== pixelsWide) canvas.width = pixelsWide;
  if (canvas.height !== pixelsHigh) canvas.height = pixelsHigh;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const style = getComputedStyle(canvas);
  const latest = samples.at(-1);
  const maximum = Math.max(0, ...samples.map(sample => sample.rates.total ?? 0));
  const ceiling = maximum || 1;
  const axisTop = integer.format(maximum);
  const axisFontPixels = 15;
  ctx.font = `700 ${axisFontPixels + 2}px system-ui, sans-serif`;
  const left = ctx.measureText(axisTop).width + 8;
  const right = width - 4;
  const top = axisFontPixels;
  const timeLabelY = height - axisFontPixels;
  const bottom = timeLabelY - axisFontPixels;
  const timeSpan = THROUGHPUT_HISTORY_SECONDS * 1000;
  const x = time => right - (latest.time - time) / timeSpan * (right - left);
  const y = rate => bottom - rate / ceiling * (bottom - top);

  ctx.setLineDash([]);
  ctx.strokeStyle = style.borderTopColor;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const level of [0, ceiling / 2, ceiling]) {
    ctx.moveTo(left, y(level));
    ctx.lineTo(right, y(level));
  }
  for (const position of [left, (left + right) / 2, right]) {
    ctx.moveTo(position, top);
    ctx.lineTo(position, bottom);
  }
  ctx.stroke();
  ctx.fillStyle = style.color;
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  if (maximum) ctx.fillText(axisTop, left - 5, top);
  ctx.font = `${axisFontPixels}px system-ui, sans-serif`;
  ctx.fillText("0", left - 5, bottom);
  ctx.fillText("Latest", right, timeLabelY);
  ctx.textAlign = "left";
  ctx.fillText(`${THROUGHPUT_HISTORY_SECONDS}s ago`, left, timeLabelY);

  const colors = Object.fromEntries(THROUGHPUT_SERIES.map(key =>
    [key, getComputedStyle(values[key].previousElementSibling).color]));
  const runs = [];
  let run = [];
  for (const sample of samples) {
    if (Number.isFinite(sample.rates.total)) {
      if (!run.length) runs.push(run);
      run.push(sample);
    } else {
      run = [];
    }
  }
  const path = (points, rate) => {
    for (const point of points) ctx.lineTo(x(point.time), y(rate(point.rates)));
  };
  const band = (points, lower, upper, color) => {
    ctx.beginPath();
    path(points, upper);
    path(points.slice().reverse(), lower);
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.24;
    ctx.fill();
    ctx.globalAlpha = 1;
  };
  const decode = rates => rates.decode;
  const total = rates => rates.total;
  for (const points of runs) {
    band(points, () => 0, decode, colors.decode);
    band(points, decode, total, colors.prefill);
    for (const key of ["decode", "total"]) {
      ctx.beginPath();
      path(points, rates => rates[key]);
      ctx.strokeStyle = colors[key];
      ctx.lineWidth = 2;
      ctx.stroke();
      if (points.at(-1) === latest) {
        ctx.fillStyle = colors[key];
        ctx.fillRect(right - 2, y(latest.rates[key]) - 2, 4, 4);
      }
    }
  }
}

export function batchPercentile(before, after, probability) {
  if (!before || before.length !== after?.length) return undefined;
  const delta = after.map((value, index) => value - before[index]);
  if (delta.some(value => !Number.isFinite(value) || value < 0)) return undefined;
  const total = delta.reduce((sum, value) => sum + value, 0);
  if (!total) return undefined;
  let rank = Math.ceil(probability * total);
  for (let i = 0; i < delta.length; i++) {
    rank -= delta[i];
    if (rank <= 0) return i + 1;
  }
}

// Translate server-monotonic sample age into the browser's monotonic clock.
function responseAgeOffset(response) {
  const text = response.headers.get("X-Vulformer-Sample-Age-Ms");
  if (!/^[0-9]+$/.test(text ?? "")) return undefined;
  const age = Number(text);
  return Number.isSafeInteger(age) ? age - performance.now() : undefined;
}

export function poll(url, schema, isActive, onDocument, onConnectivity = () => {}) {
  let validator, validatorUrl, timer, controller;
  let period = STATUS_INTERVAL_MS;

  async function refresh() {
    timer = undefined;
    if (!isActive()) return;
    const attempt = new AbortController();
    controller = attempt;
    const timeout = setTimeout(() => attempt.abort(), Math.min(120000, Math.max(8000, period * 2)));
    const target = typeof url === "function" ? url() : url;
    try {
      const response = await fetch(target, {
        headers: validator && validatorUrl === target ? { "If-None-Match": validator } : {},
        signal: attempt.signal,
        cache: "no-store",
      });
      if (controller !== attempt || !isActive()) return;
      const ageOffset = responseAgeOffset(response);
      if (response.status === 304) {
        onConnectivity(true, ageOffset);
        return;
      }
      if (!response.ok) throw new Error("Status unavailable");
      const incoming = await response.json();
      if (controller !== attempt || !isActive()) return;
      if (incoming.schema !== schema) throw new Error("Unsupported Status schema");
      if (onDocument(incoming, ageOffset, target) !== false) {
        validator = response.headers.get("ETag");
        validatorUrl = target;
        const requested = Number(incoming.publication.interval_ms);
        period = Number.isInteger(requested) && requested > 0
          ? Math.max(100, Math.min(2147483647, requested)) : STATUS_INTERVAL_MS;
      }
      onConnectivity(true);
    } catch {
      if (controller === attempt && isActive()) onConnectivity(false);
    } finally {
      clearTimeout(timeout);
      if (controller === attempt) {
        controller = undefined;
        if (isActive()) timer = setTimeout(refresh, period);
      }
    }
  }

  function stop() {
    clearTimeout(timer);
    timer = undefined;
    controller?.abort();
    controller = undefined;
  }

  return {
    sync() {
      if (!isActive()) stop();
      else if (!controller && timer === undefined) void refresh();
    },
    stop,
  };
}

function lruRate(prior, current) {
  if (!prior || !current || current.lookups <= prior.lookups || current.hits < prior.hits) return NA;
  const percent = (current.hits - prior.hits) * 100 / (current.lookups - prior.lookups);
  return node("span", percent.toFixed(1) + "%",
              percent < LOW_LRU_HIT_RATE_PERCENT ? "low-lru-hit-rate" : undefined);
}

function cpuKvUsage(value) {
  const fixed = sample(value?.cpu_kv_pool);
  const storage = sample(fixed?.storage);
  const noFixedPool = value?.cpu_kv_pool?.availability === "not_applicable";
  let dynamicBytes = 0;
  let dynamicLayers = 0;
  for (const pool of value?.gpu_kv_pools ?? []) {
    const movement = pool.maintenance;
    if (!movement || movement.availability === "not_supported") {
      dynamicLayers = NaN;
      continue;
    }
    const state = sample(movement);
    dynamicLayers += state?.active_cpu_model_layers ?? NaN;
    dynamicBytes += state?.active_cpu_storage_bytes ?? NaN;
  }
  return {
    fixed, noFixedPool, dynamicBytes, dynamicLayers,
    fixedUsedBytes: noFixedPool ? 0 : storage?.active_allocated_bytes,
  };
}

// Render one sample by ownership purpose without adding independent polling.
function renderDeviceResources(field, value, previous, cpuKv, cpuModelName, hostMemoryAvailableBytes) {
  const { fixed, noFixedPool, dynamicBytes, dynamicLayers, fixedUsedBytes } = cpuKv;
  const cpuName = cpuModelName || "CPU";
  const cpuPool = [];
  if (!noFixedPool)
    cpuPool.push(`Fixed ${kvBytes(fixedUsedBytes)}`);
  if (!Number.isFinite(dynamicBytes))
    cpuPool.push("Adaptive KV unavailable");
  else if (dynamicBytes > 0 || (noFixedPool && value.gpu_kv_pools?.length))
    cpuPool.push(`Adaptive ${kvBytes(dynamicBytes)}`);
  const executing = value.scheduling?.executing;
  const fixedActiveLayers = noFixedPool ? 0 : Number.isFinite(executing)
    ? (executing > 0 ? fixed?.layers ?? NaN : 0) : NaN;
  const cpuLayers = fixedActiveLayers + dynamicLayers;
  const emphasizeCpuKv = Number.isFinite(cpuLayers) &&
    Number.isFinite(value.cpu_dense_layers_assigned) && cpuLayers > value.cpu_dense_layers_assigned;
  const devices = [[
    cpuName, count(value.cpu_dense_layers_assigned),
    emphasizeCpuKv ? node("strong", count(cpuLayers)) : count(cpuLayers),
    cpuPool.join(" · ") || "No KV pool", NA,
  ]];
  const residency = [[
    cpuName, NA,
    mib(hostMemoryAvailableBytes),
    cpuPool.length ? kvTokenLayerEntries(value.cpu_kv_token_layer_entries) : "—",
  ]];
  const workspaces = [];
  for (const gpu of value.gpu_resources || []) {
    const pool = value.gpu_kv_pools.find(row => row.runtime === gpu.runtime);
    const layout = sample(pool?.layout);
    const movement = sample(pool?.maintenance);
    const previousGpu = previous?.gpu_resources?.find(row => row.runtime === gpu.runtime);
    devices.push([
      gpu.name, count(gpu.dense_layers_assigned),
      count(movement?.active_gpu_model_layers),
      pool ? layout && Number.isFinite(movement?.active_gpu_storage_bytes)
        ? `KV ${kvBytes(movement.active_gpu_storage_bytes)} · ${mib(layout.kv_capacity_bytes - layout.kv_used_bytes)} free`
        : "KV pool usage unavailable" : NA,
      lruRate(sample(previousGpu?.recorded_command_cache), sample(gpu.recorded_command_cache)),
    ]);
    residency.push([
      gpu.name, `CPU KV ${count(movement?.active_cpu_model_layers)} layers`,
      mib(layout?.states?.free),
      pool ? kvTokenLayerEntries(movement?.gpu_kv_token_layer_entries) : NA,
    ]);
    workspaces.push([
      gpu.name, mib(layout?.attention_workspace_bytes),
      mib(layout ? layout.slot_workspace_bytes - (layout.prefill_width_workspace_bytes ?? 0) : undefined),
      mib(layout ? layout.prefill_width_workspace_bytes ?? 0 : undefined),
      mib(layout ? layout.slot_workspace_pending_bytes ?? 0 : undefined),
    ]);
  }
  table(field("devices"), ["Device", "GEMM layers", "KV layers", "Active KV storage", "LRU hits"],
        devices, "Device resource data unavailable.");
  table(field("kv-residency"), ["Device", "CPU KV layers", "Free memory", "KV entries"],
        residency, "KV residency data unavailable.");
  table(field("workspaces"), ["Device", "Attention workspace", "Execution workspace",
                             "Prefill width workspace", "Awaiting placement"],
        workspaces, "No GPU execution workspace.");
}

function renderStageTiming(target, wrapper, constraints) {
  const current = sample(wrapper);
  const rows = [];
  if (current) {
    for (const stage of current.stages) {
      rows.push([stage.name.replaceAll("_", " "), stage.clock,
                 count(stage.count), milliseconds(stage.total_ns), milliseconds(stage.max_ns)]);
    }
  }
  if (constraints?.settled_requests) {
    rows.push(["Output constraints", "host wall", count(constraints.queries),
               milliseconds(constraints.callback_ns), NA]);
  }
  table(target, ["Stage", "Clock", "Count", "Total", "Max"], rows, statusReason(wrapper));
}

function renderDeviceTiming(devicesTarget, wrapper, previous, queueReport) {
  const current = sample(wrapper);
  const prior = current?.epoch === previous?.epoch ? previous : undefined;
  const details = [];
  for (const queue of queueReport?.devices || []) {
    const empty = queue.queue_timestamp_pairs ? milliseconds(queue.device_queue_empty_ns) : NA;
    const busy = queue.timed_operations ? milliseconds(queue.device_busy_ns) : NA;
    details.push([`GPU ${queue.runtime}`, "Queue timeline", count(queue.submissions),
                  `Busy ${busy} · queue empty ${empty}`]);
  }
  for (const operation of current?.device_operations || []) {
    details.push([`GPU ${operation.runtime}`, operation.operation.replaceAll("_", " "),
                  count(operation.submitted), milliseconds(operation.total_device_ns)]);
  }
  for (const transfer of current?.transfers || []) {
    details.push(["Transfer", transfer.direction, count(transfer.count), mib(transfer.bytes)]);
  }
  for (const fence of current?.fence_waits || []) {
    details.push([`GPU ${fence.runtime}`, fence.role, count(fence.blocking_waits), milliseconds(fence.blocking_ns)]);
  }
  for (const batch of current?.batches || []) {
    const before = prior?.batches.find(row => row.kind === batch.kind &&
      row.member_capacity === batch.member_capacity && row.row_capacity === batch.row_capacity);
    const percentiles = [0.5, 0.95, 0.99].map(q => count(batchPercentile(
      before?.member_count_histogram, batch.member_count_histogram, q)));
    details.push(["Batch", `${count(batch.row_capacity)} row capacity`, count(batch.groups),
                  `Members p50 / p95 / p99: ${percentiles.join(" / ")}`]);
  }
  table(devicesTarget, ["Source", "Work", "Operations", "Measure"], details, statusReason(wrapper));
}

function updateMemoryBar(value, fill, used, capacity) {
  const available = Number.isFinite(used) && Number.isFinite(capacity) &&
    used >= 0 && used <= capacity;
  if (!available || capacity === 0) {
    setText(value, available ? "No KV pool" : NA);
    fill.style.width = "0%";
    return;
  }
  setText(value, `${(used / 1024 ** 3).toFixed(2)} / ${(capacity / 1024 ** 3).toFixed(2)} GiB used`);
  fill.style.width = `${used / capacity * 100}%`;
}

function renderMemoryUsage(field, value, hostMemory = {}) {
  const vram = field("kv-vram");
  const devices = value?.gpu_resources ?? [];
  const pools = new Map((value?.gpu_kv_pools ?? []).map(pool => [pool.runtime, pool]));
  const rows = Math.max(1, devices.length);
  while (vram.children.length > rows) vram.lastElementChild.remove();
  for (let index = 0; index < rows; ++index) {
    const device = devices[index];
    const row = vram.children[index] ?? vram.appendChild(vram.firstElementChild.cloneNode(true));
    const label = device ? `GPU ${device.device} (${device.name}) VRAM` : "VRAM";
    setText(row.querySelector("h3"), label);
    const pool = pools.get(device?.runtime);
    const layout = sample(pool?.layout);
    const absent = value && !pool;
    const note = row.querySelector(".status-note");
    const fill = row.querySelector(".kv-memory-fill");
    const used = absent ? 0 : layout?.kv_used_bytes;
    const capacity = absent ? 0 : layout?.kv_capacity_bytes;
    const attention = layout?.attention_workspace_bytes ?? 0;
    const slots = layout?.slot_workspace_bytes ?? 0;
    const widthWorkspace = layout?.prefill_width_workspace_bytes ?? 0;
    updateMemoryBar(note, fill, used, capacity);
    fill.style.background = "";
    if (attention >= 0 && slots >= 0 && attention + slots > 0 &&
        used >= attention + slots && used <= capacity) {
      const kv = used - attention - slots;
      const kvEnd = kv / used * 100;
      const attentionEnd = (kv + attention) / used * 100;
      const fixedWorkspaceEnd = (used - widthWorkspace) / used * 100;
      fill.style.background = `linear-gradient(to right,
        var(--accent) 0 ${kvEnd}%,
        var(--workspace-attention) ${kvEnd}% ${attentionEnd}%,
        var(--workspace-slots) ${attentionEnd}% ${fixedWorkspaceEnd}%,
        var(--workspace-prefill-width) ${fixedWorkspaceEnd}% 100%)`;
    }

  }

  const { resident, available } = hostMemory;
  const residentKnown = Number.isFinite(resident) && resident >= 0;
  const availableKnown = Number.isFinite(available) && available >= 0;
  const residentLabel = residentKnown
    ? `${(resident / 1024 ** 3).toFixed(2)} GiB Vulformer` : "Vulformer memory unknown";
  const availableLabel = availableKnown
    ? `${(available / 1024 ** 3).toFixed(2)} GiB available` : "Available memory unknown";
  setText(field("main-memory-value"), `${residentLabel} · ${availableLabel}`);
  const scale = residentKnown && availableKnown ? resident + available : 0;
  field("main-memory-fill").style.width = scale > 0 ? `${resident / scale * 100}%` : "0%";
}

async function copyLog(output) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(output.textContent);
      return true;
    }
  } catch {
    // Continue with selected text on a listener without secure context.
  }
  const selection = window.getSelection();
  if (!selection) return false;
  const range = document.createRange();
  range.selectNodeContents(output);
  selection.removeAllRanges();
  selection.addRange(range);
  return typeof document.execCommand === "function" && document.execCommand("copy");
}

export function mountStatus(root, { isVisible = () => true } = {}) {
  const field = name => root.querySelector("#status-" + name);
  const lifetime = new AbortController();
  const connection = field("connection");
  const renderActiveRequests = mountActiveRequests(field("request-rows"), field("request-note"));
  const logOutput = field("log");
  const enableLog = field("enable-log");
  const displayed = () => isVisible() && !document.hidden;
  const throughputCanvas = field("throughput-chart");
  const throughputValues = Object.fromEntries(THROUGHPUT_SERIES.map(key =>
    [key, field("throughput-" + key)]));
  const throughputSamples = [];
  const redrawThroughput = () => {
    if (displayed()) drawThroughput(throughputCanvas, throughputValues, throughputSamples);
  };
  const throughputResize = new ResizeObserver(redrawThroughput);
  throughputResize.observe(throughputCanvas);
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener(
    "change", redrawThroughput, { signal: lifetime.signal });
  const retired = new Set();
  const latestByProjection = new Map();
  const stageTiming = field("stage-timing-details");
  const deviceTiming = field("device-timing-details");
  let latest, lastService, lastTiming;
  let throughputStream;
  let throughputArrival, throughputEpoch;
  let statusHealthy = true;
  let statusAgeOffset;
  const lineInput = field("log-lines");
  const logLines = [];
  let logCapacity = Number(lineInput.value);
  let logTextDirty = false;
  let logPaused = false, logSequence = 0n, logEpoch, lastDiagnostics;

  function sourceAge(offset) {
    return offset === undefined ? Infinity : performance.now() + offset;
  }

  // Keep the visible history bounded even after a background-tab timer pause.
  function appendThroughput(time, rates) {
    const cutoff = time - THROUGHPUT_HISTORY_SECONDS * 1000;
    while (throughputSamples.length && throughputSamples[0].time < cutoff)
      throughputSamples.shift();
    throughputSamples.push({ time, rates });
    for (const key of THROUGHPUT_SERIES) setText(throughputValues[key], rate(rates[key]));
  }

  // A pending/unchanged response must not freeze the chart's time axis. Empty
  // seconds are display data only; they never become native counter samples.
  function advanceThroughputGaps() {
    if (!throughputArrival) return;
    const elapsed = Math.floor((performance.now() - throughputArrival.received) / STATUS_INTERVAL_MS);
    const end = throughputArrival.time + elapsed * STATUS_INTERVAL_MS;
    const begin = Math.max((throughputSamples.at(-1)?.time ?? end) + STATUS_INTERVAL_MS,
                          end - THROUGHPUT_HISTORY_SECONDS * 1000);
    if (begin > end) return;
    for (let time = begin; time <= end; time += STATUS_INTERVAL_MS)
      appendThroughput(time, {});
    redrawThroughput();
  }

  function updateThroughput(samples, initial) {
    const epoch = samples.at(-1).source.epoch;
    if (retired.has(epoch)) return;
    if (initial || throughputEpoch !== epoch) throughputSamples.length = 0;
    throughputEpoch = epoch;
    const time = samples.at(-1).source.captured_monotonic_ms;
    throughputArrival = { time, received: performance.now() };
    // Replace display gaps with the engine windows delivered after a delay.
    const firstTime = samples[0].source.captured_monotonic_ms;
    while (throughputSamples.length && throughputSamples.at(-1).time >= firstTime)
      throughputSamples.pop();
    const begin = Math.max((throughputSamples.at(-1)?.time ?? firstTime) + STATUS_INTERVAL_MS,
                          time - THROUGHPUT_HISTORY_SECONDS * 1000);
    for (let missing = begin; missing < firstTime; missing += STATUS_INTERVAL_MS)
      appendThroughput(missing, {});
    for (const sample of samples)
      appendThroughput(sample.source.captured_monotonic_ms, throughputRates(sample));
    redrawThroughput();
  }

  function syncThroughput() {
    if (!displayed()) {
      throughputStream?.close();
      throughputStream = undefined;
      throughputArrival = undefined;
      return;
    }
    if (throughputStream) return;
    const stream = new EventSource("/vulformer/v1/throughput/stream");
    throughputStream = stream;
    // EventSource reconnects automatically. Every connection starts with
    // authoritative history, even after a server restart or a long absence.
    let initial = true;
    stream.onopen = () => { initial = true; };
    stream.onmessage = event => {
      if (stream !== throughputStream || !displayed()) return;
      updateThroughput(JSON.parse(event.data), initial);
      initial = false;
    };
  }

  const shutdownButton = field("shutdown");
  const shutdownMessage = field("shutdown-message");
  let shutdownRequested = false;
  if (window.top === window) {
    field("shutdown-controls").hidden = false;
    shutdownButton.addEventListener("click", async () => {
      const state = statusHealthy && latest?.service.availability === "available"
        ? lastService?.scheduling : undefined;
      const activity = state
        ? `Executing: ${count(state.executing)}. Pending: ${count(state.pending)}.`
        : "The current request count is unavailable.";
      if (!window.confirm(`Shut down the Vulformer server?\n\n${activity}\nThis will interrupt unfinished requests in all tabs.`)) return;
      shutdownButton.disabled = true;
      setText(shutdownMessage, "Requesting shutdown…");
      try {
        const response = await fetch("/vulformer/v1/shutdown", {
          method: "POST", headers: { "X-Vulformer-Shutdown": "confirm" },
          mode: "same-origin", redirect: "error", signal: lifetime.signal
        });
        if (response.status !== 202) throw new Error();
        shutdownRequested = true;
        updateConnection();
      } catch {
        if (lifetime.signal.aborted) return;
        shutdownButton.disabled = false;
        setText(shutdownMessage, "Shutdown was not confirmed. Check the server.");
      }
    }, { signal: lifetime.signal });
  }

  function updateConnection() {
    if (shutdownRequested) {
      connection.dataset.state = "stale";
      const message = statusHealthy ? "Shutting down…" : "Server stopped";
      setText(connection, message);
      setText(shutdownMessage, message);
      if (!statusHealthy) detach();
      return;
    }
    if (!latest) {
      connection.dataset.state = statusHealthy ? "stale" : "error";
      setText(connection, statusHealthy ? "Connecting" : "Status unavailable");
      return;
    }
    const value = latest.service;
    const age = sourceAge(statusAgeOffset);
    const stale = !statusHealthy ||
      (value.source && age > latest.publication.interval_ms * 3);
    connection.dataset.state = stale ? "stale" : value.availability === "available" ? "ready" : "stale";
    setText(connection, stale ? "Stale" : value.availability === "available"
      ? value.scheduling.lifecycle : statusReason(value));
    const captured = new Date(value.source?.captured_unix_ms);
    if (Number.isFinite(captured.getTime())) {
      field("time").dateTime = captured.toISOString();
      setText(field("time"), Number.isFinite(age)
        ? `Sampled ${Math.floor(Math.max(0, age) / 1000)}s ago` : "Sample age unavailable");
    } else {
      field("time").removeAttribute("datetime");
      setText(field("time"), "");
    }
  }

  function trimLog() {
    if (logLines.length > logCapacity) {
      logLines.splice(0, logLines.length - logCapacity);
      logTextDirty = true;
    }
  }

  function captureLog(incoming) {
    if (!enableLog.checked) return;
    if (logEpoch !== incoming.publication.epoch) {
      logEpoch = incoming.publication.epoch;
      logSequence = 0n;
      logLines.length = 0;
      logTextDirty = true;
    }
    lastDiagnostics = incoming.diagnostics;
    const log = sample(incoming.diagnostics);
    if (!log) return;
    for (const row of log.records) {
      const sequence = BigInt(row.sequence);
      if (sequence <= logSequence) continue;
      const timestamp = new Date(row.unix_ms).toISOString();
      const text = row.text.trimEnd() + (row.truncated ? " [truncated]" : "");
      for (const line of text.split("\n")) logLines.push(`${timestamp} ${line}`);
      logSequence = sequence;
      logTextDirty = true;
    }
    trimLog();
  }

  function renderLog() {
    if (!enableLog.checked) {
      setText(field("log-state"), "Disabled");
      return;
    }
    if (logPaused) {
      setText(field("log-state"), "Paused");
      return;
    }
    const log = sample(lastDiagnostics);
    if (logTextDirty) {
      setText(logOutput, logLines.join("\n"));
      logTextDirty = false;
    }
    if (!log) {
      setText(field("log-state"), statusReason(lastDiagnostics));
      return;
    }
    setText(field("log-state"), `${count(logLines.length)} lines · ${count(log.overwritten)} overwritten on server · ${count(log.dropped)} dropped on server`);
    if (field("follow-log").checked) logOutput.scrollTop = logOutput.scrollHeight;
  }

  function renderStatus(incoming, ageOffset, projection) {
    if (!acceptsPublication(latestByProjection.get(projection), incoming, retired)) return false;
    if (latest && latest.publication.epoch !== incoming.publication.epoch) {
      retired.add(latest.publication.epoch);
      if (retired.size > 8) retired.delete(retired.values().next().value);
      lastService = undefined;
      lastTiming = undefined;
      latestByProjection.clear();
      if (retired.has(throughputEpoch)) {
        throughputArrival = undefined;
        throughputEpoch = undefined;
        throughputSamples.length = 0;
        for (const key of THROUGHPUT_SERIES) setText(throughputValues[key], NA);
        redrawThroughput();
      }
      renderActiveRequests();
    }
    latest = incoming;
    latestByProjection.set(projection, incoming);
    statusAgeOffset = ageOffset;
    setText(field("model"), incoming.model_display_name);
    renderMtp(field, incoming.mtp);
    const hostMemory = { resident: incoming.process_resident_memory_bytes,
                         available: incoming.host_memory_available_bytes };
    const source = incoming.service.source;
    const previousSource = lastService?.source;
    // Cached projections have independent publication sequences. A panel
    // toggle may supply older service data, while its timing is still useful.
    const olderService = source && previousSource &&
      source.epoch === previousSource.epoch &&
      BigInt(source.sequence) < BigInt(previousSource.sequence);
    if (incoming.service.availability === "available" && !olderService) {
      const value = incoming.service;
      const state = value.scheduling;
      setText(field("physical-rows"), count(state.physical_rows));
      setText(field("backing-rows"), count(state.backing_rows));
      setText(field("mtp-attention-rows"), count(state.mtp_attention_rows));
      renderCohortRows(field("cohort-rows"), state.submitted_cohorts,
                       state.cpu_attention_reserved_rows, state.submitted_cohort_maintenance_drains);
      const prior = lastService?.source.epoch === value.source.epoch ? lastService : undefined;
      const pools = value.gpu_kv_pools;
      setText(field("defragmentations"), count(pools?.reduce(
        (total, pool) => total + pool.defragmentations, 0)));
      setText(field("width-changes"), count(state.width_change_count));
      setText(field("stop-the-world"), count(state.stop_the_world_count));
      const maintenance = pools?.filter(pool => pool.maintenance?.availability !== "not_supported")
        .map(pool => sample(pool.maintenance));
      for (const direction of ["promoted", "demoted"]) {
        const fieldName = `kv-${direction}-layers`;
        const totals = maintenance?.map(stats => stats?.[`${direction}_layers`]);
        if (totals?.every(Number.isFinite))
          setText(field(fieldName), count(totals.reduce((total, layers) => total + layers, 0)));
        else if (!prior)
          setText(field(fieldName), NA);
      }
      const commandCaches = value.gpu_resources?.map(gpu => sample(gpu.recorded_command_cache));
      for (const name of ["misses", "evictions"]) {
        const perDevice = commandCaches?.map(cache => cache?.[name]);
        if (perDevice?.length && perDevice.every(Number.isFinite))
          setText(field(`lru-${name}`), count(perDevice.reduce((total, device) => total + device, 0)));
        else if (!prior)
          setText(field(`lru-${name}`), NA);
      }
      const cpu = sample(value.cpu_executor);
      metrics(field("requests-summary"), [
        ["Executing", count(state.executing), "requests-executing"], ["Pending", count(state.pending)],
        ["Completed", count(state.outcomes.completed)], ["Cancelled", count(state.outcomes.cancelled)],
        ["Capacity rejections", count(state.outcomes.capacity_rejections)],
        ...(incoming.settings?.admission ? [
          ["Execution slots", count(incoming.settings.admission.allocated_capacity)]
        ] : []),
      ]);
      metrics(field("executor"), [
        ["Workers", cpu ? `${count(cpu.live_workers)} / ${count(cpu.configured_workers)}` : NA],
        ["Active workers", count(cpu?.active_workers)],
      ]);
      const cpuKv = cpuKvUsage(value);
      renderDeviceResources(field, value, prior, cpuKv, incoming.cpu_model_name, incoming.host_memory_available_bytes);
      renderMemoryUsage(field, value, hostMemory);
      renderActiveRequests(state, { maintenancePaused: value.kv_maintenance_paused });
      const groups = [
        ...state.traversals.map(row =>
          ["Traversal " + row.id, "—", row.members.map(member => member.identity.request).join(", ")]),
        ...state.physical_claims.map(row =>
          [`Claim ${row.slot}${row.whole_decode ? " · all layers" : ""}`,
           count(row.rows), row.members.map(member => `${member.identity.request} (${member.rows})`).join(", ")]),
      ];
      table(field("cohorts"), ["Group", "Packed rows", "Requests"], groups,
            "No live GPU cohort claims.", state.traversal_records + state.physical_claim_records);
      if (prior?.source.sequence !== value.source.sequence) lastService = value;
    } else if (!lastService) {
      renderMemoryUsage(field, undefined, hostMemory);
      setText(field("physical-rows"), NA);
      setText(field("backing-rows"), NA);
      setText(field("mtp-attention-rows"), NA);
      setText(field("cohort-rows"), "-");
      setText(field("defragmentations"), NA);
      setText(field("width-changes"), NA);
      setText(field("stop-the-world"), NA);
      setText(field("kv-promoted-layers"), NA);
      setText(field("kv-demoted-layers"), NA);
      setText(field("lru-misses"), NA);
      setText(field("lru-evictions"), NA);
      const reason = statusReason(incoming.service);
      metrics(field("requests-summary"), [["Executing", NA, "requests-executing"], ["Pending", NA], ["Completed", NA]]);
      metrics(field("executor"), [["Workers", NA], ["Active workers", NA]]);
      renderActiveRequests(undefined, {
        empty: reason, maintenancePaused: incoming.service.kv_maintenance_paused
      });
      for (const target of ["devices", "kv-residency", "workspaces", "cohorts"])
        field(target).replaceChildren(node("p", reason, "status-note"));
    }
    if (stageTiming.open)
      renderStageTiming(field("timing"), incoming.timing, sample(incoming.constraints));
    if (deviceTiming.open) {
      renderDeviceTiming(field("device-timing"), incoming.timing, lastTiming,
                         sample(incoming.queue_timing));
      lastTiming = sample(incoming.timing) ?? lastTiming;
    }
    renderChatTemplate(field, incoming.chat_template);
    const logging = incoming.diagnostic_logging;
    metrics(field("diagnostic-storage"), [
      ["Logging", logging?.enabled ? (logging.writable === false ? "Write failed" : "Enabled") : "Disabled"],
      ...(logging?.enabled ? [["Log level", count(logging.log_level)]] : []),
      ...(Number.isFinite(logging?.used_bytes) ? [
        ["Log storage", `${mib(logging.used_bytes)} / ${mib(logging.budget_bytes)}`],
        ...(logging.has_previous_crash ? [
          ["Last abnormal run", `${mib(logging.previous_crash_bytes)}`]
        ] : []),
      ] : []),
    ]);
    field("diagnostic-downloads").hidden = !logging?.enabled;
    field("diagnostic-previous").hidden = !logging?.has_previous_crash;
    captureLog(incoming);
    renderLog();
    updateConnection();
  }

  field("pause-log").addEventListener("click", event => {
    logPaused = !logPaused;
    setText(event.currentTarget, logPaused ? "Resume" : "Pause");
    renderLog();
  }, { signal: lifetime.signal });
  lineInput.addEventListener("change", () => {
    const value = lineInput.valueAsNumber;
    if (Number.isSafeInteger(value) && value >= 1) logCapacity = value;
    lineInput.value = String(logCapacity);
    trimLog();
    renderLog();
  }, { signal: lifetime.signal });
  field("follow-log").addEventListener("change", renderLog, { signal: lifetime.signal });
  field("clear-log").addEventListener("click", () => {
    logLines.length = 0;
    logOutput.textContent = "";
    renderLog();
  }, { signal: lifetime.signal });
  field("copy-log").addEventListener("click", async () => {
    const copied = await copyLog(logOutput);
    setText(field("log-state"), copied ? "Copied" : "Select the log text to copy it.");
  }, { signal: lifetime.signal });

  const timingUrl = () => STATUS + "?timing=" +
    (stageTiming.open ? deviceTiming.open ? "all" : "stages"
                      : deviceTiming.open ? "devices" : "none");
  const statusPoll = poll(timingUrl, "vulformer.status.v2", displayed, renderStatus, (healthy, ageOffset) => {
    statusHealthy = healthy;
    if (ageOffset !== undefined)
      statusAgeOffset = Math.max(statusAgeOffset ?? ageOffset, ageOffset);
    updateConnection();
  });
  for (const details of [stageTiming, deviceTiming]) {
    details.addEventListener("toggle", () => {
      statusPoll.stop();
      statusPoll.sync();
    }, { signal: lifetime.signal });
  }
  // Foreground Status already carries the log. Request only the log when
  // collecting in the background so there is no second scheduling snapshot.
  const logPoll = poll(RUNTIME_LOG, "vulformer.runtime-log.v1",
                       () => enableLog.checked && !displayed(), captureLog);
  function syncPolling() {
    syncThroughput();
    statusPoll.sync();
    logPoll.sync();
    if (displayed()) {
      renderLog();
      advanceThroughputGaps();
      redrawThroughput();
    }
  }
  function updateLogControls() {
    logOutput.hidden = !enableLog.checked;
    for (const name of ["follow-log", "pause-log", "copy-log", "clear-log"]) {
      field(name).disabled = !enableLog.checked;
    }
    if (latest && enableLog.checked && logEpoch === undefined) captureLog(latest);
    syncPolling();
  }
  enableLog.addEventListener("change", updateLogControls, { signal: lifetime.signal });
  document.addEventListener("visibilitychange", syncPolling, { signal: lifetime.signal });
  window.addEventListener("hashchange", syncPolling, { signal: lifetime.signal });
  updateLogControls();
  const ageTimer = setInterval(() => {
    advanceThroughputGaps();
    if (displayed()) updateConnection();
  }, 1000);
  return detach;
  function detach() {
    if (lifetime.signal.aborted) return;
    lifetime.abort();
    throughputStream?.close();
    throughputResize.disconnect();
    statusPoll.stop();
    logPoll.stop();
    clearInterval(ageTimer);
  };
}

const page = typeof document === "undefined" ? null :
  document.querySelector("body.status-page > #status");
if (page) {
  let stop = mountStatus(page);
  window.addEventListener("pagehide", () => stop());
  window.addEventListener("pageshow", event => {
    if (event.persisted) stop = mountStatus(page);
  });
}
