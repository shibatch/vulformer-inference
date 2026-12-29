// Resolve names only inside the virtual workspace; there is no host path.
export function pathName(value) {
  if (typeof value !== "string" || !value ||
      /[\\:\x00-\x1f\x7f]/u.test(value) ||
      value.split("/").some(part => !part || part === "." || part === ".."))
    throw new Error("Use a relative workspace path without empty or parent components.");
  return value;
}

function base64(bytes) {
  const blockSize = 8192;
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += blockSize)
    binary += String.fromCharCode(...bytes.subarray(offset, offset + blockSize));
  return btoa(binary);
}

const READ_PAGE_SIZE = 32 * 1024;
const SEARCH_RESULT_LIMIT = 100;
const SEARCH_LINE_LENGTH = 512;
const SEARCH_BUDGET_MS = 3000;

// Cut text at a UTF-16 boundary without splitting a surrogate pair.
function textBoundary(text, end) {
  const previous = text.charCodeAt(end - 1);
  const next = text.charCodeAt(end);
  return previous >= 0xd800 && previous <= 0xdbff && next >= 0xdc00 && next <= 0xdfff ? end - 1 : end;
}

// Return a bounded binary or text range with a cursor for the unread part.
function readRange(path, entry, { offset = 0, limit, column = 0 }) {
  if (entry.text === undefined) {
    if (column !== 0) throw new Error("Column applies only to text files.");
    const size = entry.data.byteLength;
    if (offset > size) throw new Error(`Byte offset exceeds the file size (${size}).`);
    const end = offset + Math.min(limit ?? READ_PAGE_SIZE, READ_PAGE_SIZE, size - offset);
    return { path, bytes: size, encoding: "base64", offset,
      data: base64(entry.data.subarray(offset, end)), truncated: end < size,
      ...(end < size ? { next_offset: end } : {}) };
  }
  const lines = entry.text ? entry.text.split("\n") : [];
  if (offset > lines.length || (column && (column >= (lines[offset]?.length ?? 0) ||
      textBoundary(lines[offset], column) !== column)))
    throw new Error(`Invalid text range for ${lines.length} lines.`);
  const end = offset + Math.min(limit ?? lines.length, lines.length - offset);
  const parts = [];
  let remaining = READ_PAGE_SIZE;
  let index = offset;
  let continuationColumn = 0;
  for (; index < end; ++index) {
    const start = index === offset ? column : 0;
    const line = lines[index];
    if (parts.length) {
      if (!remaining) break;
      --remaining;
    }
    const stop = textBoundary(line, start + remaining);
    if (stop === start && start < line.length) break;
    const part = line.slice(start, stop);
    parts.push(part);
    remaining -= part.length;
    if (stop < line.length) {
      continuationColumn = stop;
      break;
    }
  }
  const truncated = index < lines.length;
  return { path, text: parts.join("\n"), lines: lines.length,
    start_line: parts.length ? offset + 1 : null,
    end_line: parts.length ? offset + parts.length : null,
    ...(column ? { column } : {}), truncated,
    ...(truncated ? { next_offset: index, ...(continuationColumn ? { next_column: continuationColumn } : {}) } : {}) };
}

// Match '*' and '?' within one path component and '**' across components.
// This function and the search engine below run in a disposable worker.
function globMatcher(pattern) {
  if (!pattern || pattern.startsWith("/") || pattern.includes("\\"))
    throw new Error("Use a relative glob with *, ? or ** wildcards.");
  const segments = pattern.split("/");
  if (segments.some(part => !part || part === "." || part === ".."))
    throw new Error("A glob cannot contain empty or parent path components.");
  const expression = segments.map((segment, index) => {
    if (segment === "**") return index === segments.length - 1 ? ".*" : "(?:[^/]+/)*";
    const part = [...segment].map(character => {
      if (character === "*") return "[^/]*";
      if (character === "?") return "[^/]";
      return /[\\^$.*+?()[\]{}|]/u.test(character) ? `\\${character}` : character;
    }).join("");
    return part + (index === segments.length - 1 ? "" : "/");
  }).join("");
  return new RegExp(`^(?:${expression})$`, "u");
}

// Find bounded path metadata or first-match excerpts with source positions.
function searchFiles({ files, glob, pattern, limit, lineLength }) {
  const eligible = glob === undefined ? null : globMatcher(glob);
  const regex = pattern === undefined ? null : new RegExp(pattern, "iu");
  const matches = [];
  for (const { info, relative, text } of files) {
    if (eligible && !eligible.test(relative)) continue;
    if (!regex) {
      if (matches.length === limit) return { files: matches, truncated: true };
      matches.push(info);
      continue;
    }
    if (text === undefined) continue;
    let number = 0;
    for (const line of text.split(/\r?\n/u)) {
      ++number;
      const match = regex.exec(line);
      if (!match) continue;
      if (matches.length === limit) return { matches, truncated: true };
      const start = textBoundary(line, Math.max(0, match.index - Math.floor(lineLength / 4)));
      const end = textBoundary(line, Math.min(line.length, start + lineLength));
      matches.push({ path: info.path, line: number, column: match.index + 1,
        text: line.slice(start, end), ...(start || end < line.length ? { excerpt_column: start + 1 } : {}) });
    }
  }
  return { [regex ? "matches" : "files"]: matches, truncated: false };
}

// Give a costly user pattern its own cancellable worker, without executing
// pattern text as JavaScript or giving the worker any workspace authority.
function runSearch(data, signal) {
  signal.throwIfAborted();
  const source = `${textBoundary}\n${globMatcher}\n${searchFiles}\n${
    function receive({ data }) {
      try { postMessage({ result: searchFiles(data) }); }
      catch (error) { postMessage({ error: error.message }); }
    }
  }\nonmessage = receive;`;
  const url = URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
  let worker;
  try { worker = new Worker(url); }
  finally { URL.revokeObjectURL(url); }
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => fail(new Error("Search took too long. Use a simpler pattern or narrow the path.")),
      SEARCH_BUDGET_MS);
    function cleanUp() {
      worker.terminate();
      clearTimeout(timer);
      signal.removeEventListener("abort", abort);
    }
    function fail(error) {
      cleanUp();
      reject(error);
    }
    function abort() { fail(signal.reason); }
    signal.addEventListener("abort", abort, { once: true });
    worker.onmessage = ({ data: reply }) => {
      if (reply.error !== undefined) return fail(new Error(reply.error));
      cleanUp();
      resolve(reply.result);
    };
    worker.onerror = event => fail(new Error(event.message || "Could not search the workspace."));
    try { worker.postMessage(data); }
    catch (error) { fail(error); }
  });
}

const previewMediaTypes = new Map(Object.entries({
  apng: "image/apng", avif: "image/avif", bmp: "image/bmp", gif: "image/gif",
  ico: "image/x-icon", jpg: "image/jpeg", jpeg: "image/jpeg", png: "image/png",
  svg: "image/svg+xml", webp: "image/webp", mp3: "audio/mpeg", wav: "audio/wav",
  ogg: "audio/ogg", mp4: "video/mp4", webm: "video/webm", json: "application/json"
}));

function crc32(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; ++bit)
      crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

// Stored ZIP32 entries keep the archive entirely in the browser. Check the
// format's field widths at export rather than limiting the workspace.
function workspaceZip(files) {
  const zip16 = 0xffff;
  const zip32 = 0xffffffff;
  if (files.size >= zip16) throw new Error("The number of files requires ZIP64 export.");
  const encoder = new TextEncoder();
  const local = [];
  const directory = [];
  const utf8Flag = 1 << 11;
  const firstDosDate = (1 << 5) | 1;
  let fileOffset = 0;
  let directoryBytes = 0;
  for (const [path, { data }] of files) {
    const name = encoder.encode(path);
    if (name.byteLength > zip16) throw new Error(`A workspace path exceeds the ZIP filename field: ${path}`);
    if (fileOffset + 30 + name.byteLength + data.byteLength >= zip32 ||
        directoryBytes + 46 + name.byteLength >= zip32)
      throw new Error("The workspace archive requires ZIP64 export.");
    const checksum = crc32(data);
    const header = new Uint8Array(30 + name.byteLength);
    const entry = new DataView(header.buffer);
    entry.setUint32(0, 0x04034b50, true);
    entry.setUint16(4, 20, true);
    entry.setUint16(6, utf8Flag, true);
    entry.setUint16(12, firstDosDate, true);
    entry.setUint32(14, checksum, true);
    entry.setUint32(18, data.byteLength, true);
    entry.setUint32(22, data.byteLength, true);
    entry.setUint16(26, name.byteLength, true);
    header.set(name, 30);
    local.push(header, data);

    const record = new Uint8Array(46 + name.byteLength);
    const index = new DataView(record.buffer);
    index.setUint32(0, 0x02014b50, true);
    index.setUint16(4, 20, true);
    index.setUint16(6, 20, true);
    index.setUint16(8, utf8Flag, true);
    index.setUint16(14, firstDosDate, true);
    index.setUint32(16, checksum, true);
    index.setUint32(20, data.byteLength, true);
    index.setUint32(24, data.byteLength, true);
    index.setUint16(28, name.byteLength, true);
    index.setUint32(42, fileOffset, true);
    record.set(name, 46);
    directory.push(record);
    directoryBytes += record.byteLength;
    fileOffset += header.byteLength + data.byteLength;
  }
  const footer = new DataView(new ArrayBuffer(22));
  footer.setUint32(0, 0x06054b50, true);
  footer.setUint16(8, files.size, true);
  footer.setUint16(10, files.size, true);
  footer.setUint32(12, directoryBytes, true);
  footer.setUint32(16, fileOffset, true);
  return new Blob([...local, ...directory, footer.buffer], { type: "application/zip" });
}

// Owns immutable file records and active model history for one conversation in
// this page. Every content or membership change advances the file revision.
export class CodingWorkspace {
  #files = new Map();
  #recentFiles = new Set();
  #revision = 0;

  previewPath = null;
  get fileCount() { return this.#files.size; }
  get revision() { return this.#revision; }

  hasFile(path) { return this.#files.has(path); }

  archive() {
    return workspaceZip(this.#files);
  }

  previewAssets() {
    return [...this.#files].map(([path, { data, text, mediaType }]) => {
      const type = mediaType?.split(";", 1)[0];
      const usableType = type && type !== "application/octet-stream" &&
        /^[a-z0-9][a-z0-9.+_-]*\/[a-z0-9][a-z0-9.+_-]*$/i.test(type);
      const extension = path.split(".").at(-1).toLowerCase();
      const inferred = previewMediaTypes.get(extension) ??
        (text === undefined ? "application/octet-stream" : "text/plain");
      return [path, usableType ? type : inferred, base64(data)];
    });
  }

  inventory() {
    return [...this.#files].sort(([left], [right]) => left.localeCompare(right))
      .map(([path, { data, text, mediaType }]) => ({ path, bytes: data.byteLength,
        ...(mediaType === undefined ? {} : {
          media_type: mediaType, encoding: text === undefined ? "base64" : "utf-8"
        })
      }));
  }

  uploadedFiles() {
    return this.inventory().filter(file => file.media_type !== undefined);
  }

  async importFiles(files) {
    // The composer holds its import operation until all reads complete. Only
    // a complete batch enters the workspace, preserving the exact file bytes.
    const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
    const entries = await Promise.all(files.map(async file => {
      const name = pathName(file.name);
      const data = new Uint8Array(await file.arrayBuffer());
      let text;
      if (!data.includes(0)) {
        try { text = decoder.decode(data); }
        catch (error) { if (!(error instanceof TypeError)) throw error; }
      }
      return [name, { data, text, mediaType: file.type || "application/octet-stream" }];
    }));
    for (const [name, entry] of entries) this.#files.set(name, entry);
    ++this.#revision;
  }

  read(path) {
    const name = pathName(path);
    const entry = this.#file(name);
    this.#touch(name);
    return entry.text ?? entry.data;
  }

  // Range access touches source only after validating the request.
  range(path, range) {
    const name = pathName(path);
    const result = readRange(name, this.#file(name), range);
    this.#touch(name);
    return result;
  }

  write(path, text) {
    const name = pathName(path);
    if (typeof text !== "string") throw new Error("File text must be a string.");
    const existing = this.#files.get(name);
    if (existing?.text === text) {
      this.#touch(name);
      return { path: name, bytes: existing.data.byteLength };
    }
    const data = new TextEncoder().encode(text);
    const mediaType = existing?.mediaType;
    this.#files.set(name, { data, text, mediaType });
    this.#touch(name);
    ++this.#revision;
    return { path: name, bytes: data.byteLength };
  }

  // Count exact, non-overlapping literals before applying an atomic edit.
  edit(path, oldText, newText, replaceAll) {
    const name = pathName(path);
    const { text } = this.#file(name);
    if (text === undefined) throw new Error(`Cannot edit a binary file: ${name}`);
    const first = text.indexOf(oldText);
    if (first < 0) throw new Error(`Exact text was not found in ${name}. Read the current lines and try again.`);
    const second = text.indexOf(oldText, first + oldText.length);
    if (second >= 0 && !replaceAll)
      throw new Error(`Exact text occurs more than once in ${name}. Include surrounding text or set replace_all.`);
    const parts = text.split(oldText);
    return { ...this.write(name, parts.join(newText)), replacements: parts.length - 1 };
  }

  // Delete a file and its recency entry as one workspace revision.
  remove(path) {
    const name = pathName(path);
    this.#file(name);
    this.#files.delete(name);
    this.#recentFiles.delete(name);
    if (this.previewPath === name) this.previewPath = null;
    ++this.#revision;
    return { path: name };
  }

  // Validate both names and destination ownership before publishing the entry.
  transfer(source, destination, move) {
    const from = pathName(source);
    const to = pathName(destination);
    const entry = this.#file(from);
    if (this.#files.has(to)) throw new Error(`Destination already exists: ${to}`);
    // The records are immutable. Future writes replace only their named entry.
    this.#files.set(to, entry);
    this.#touch(to);
    if (move) {
      this.#files.delete(from);
      this.#recentFiles.delete(from);
      if (this.previewPath === from) this.previewPath = to;
    }
    ++this.#revision;
    return { source_path: from, destination_path: to, bytes: entry.data.byteLength };
  }

  // Snapshot only metadata and eligible text for search; binary stays local.
  search({ path, glob, pattern, limit }, signal) {
    const root = path === undefined ? null : pathName(path);
    const inventory = this.inventory().filter(info => !root || info.path === root || info.path.startsWith(`${root}/`));
    if (root && !inventory.length) throw new Error(`Workspace path not found: ${root}`);
    const files = inventory.map(info => ({ info,
      relative: !root ? info.path : info.path === root ? root.split("/").at(-1) : info.path.slice(root.length + 1),
      text: pattern === undefined ? undefined : this.#files.get(info.path).text
    }));
    return runSearch({ files, glob, pattern,
      limit: Math.min(limit ?? SEARCH_RESULT_LIMIT, SEARCH_RESULT_LIMIT), lineLength: SEARCH_LINE_LENGTH }, signal);
  }

  #file(path) {
    const entry = this.#files.get(path);
    if (!entry) throw new Error(`File not found: ${path}`);
    return entry;
  }

  #touch(path) {
    this.#recentFiles.delete(path);
    this.#recentFiles.add(path);
  }

  compactionFiles() {
    const recent = [...this.#recentFiles].reverse().map(path => {
      const { text } = this.#files.get(path);
      return text === undefined ? { path } : { path, text };
    });
    const other = this.inventory().filter(({ path }) => !this.#recentFiles.has(path)).map(({ path }) => ({ path }));
    return [...recent, ...other];
  }

}
