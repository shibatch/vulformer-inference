import { AgentClient, agentRequestId } from "./agent-client.js";
import { requestErrorMessage } from "./responses-client.js";
import { pathName } from "./coding-workspace.js";
import codingLibraries from "./coding-libraries.json" with { type: "json" };
export { CodingWorkspace } from "./coding-workspace.js";

const PATH = { type: "string", minLength: 1 };
const TEXT = { type: "string" };
const POSITIVE_INTEGER = { type: "integer", minimum: 1 };
const NONNEGATIVE_INTEGER = { type: "integer", minimum: 0 };
const TWO_FILE_PATHS = { source_path: PATH, destination_path: PATH };
const TWO_FILE_ARGS = ["source_path", "destination_path"];
const TOOL_SPECS = [
  ["read_file", "Read a relative workspace file. Offset is a zero-based line for text or byte for binary. Limit counts lines or bytes. Use next_offset and next_column to continue truncated results. Column is a zero-based UTF-16 offset on the first text line.",
    { file_path: PATH, offset: NONNEGATIVE_INTEGER, limit: POSITIVE_INTEGER, column: NONNEGATIVE_INTEGER }, ["file_path"]],
  ["write_file", "Create or replace a virtual text file with the complete supplied content.",
    { file_path: PATH, content: TEXT }, ["file_path", "content"]],
  ["edit", "Replace one exact string in a text file. Include enough surrounding text to identify one occurrence. Set replace_all only to replace every exact occurrence.",
    { file_path: PATH, old_string: PATH, new_string: TEXT, replace_all: { type: "boolean" } },
    ["file_path", "old_string", "new_string"]],
  ["glob", "Find workspace files and their metadata by relative path. Use **/* to list all files, * and ? within components, and ** across components. An optional path narrows the search.",
    { pattern: PATH, path: PATH }, ["pattern"]],
  ["grep_search", "Find matching lines in workspace text files with a case-insensitive JavaScript regular expression. Optionally narrow to a file or directory path, a glob, and a result limit.",
    { pattern: PATH, path: PATH, glob: PATH, limit: POSITIVE_INTEGER }, ["pattern"]],
  ["delete_file", "Delete an existing virtual workspace file by relative path.", { file_path: PATH }, ["file_path"]],
  ["move_file", "Move or rename a workspace file. The destination must be unused.", TWO_FILE_PATHS, TWO_FILE_ARGS],
  ["copy_file", "Copy a workspace file, including binary bytes, to an unused destination.", TWO_FILE_PATHS, TWO_FILE_ARGS],
  ["execute_js", "Run a JavaScript function body in an isolated worker. Return a JSON value. The files argument contains explicitly selected files keyed by path, as strings for text or Uint8Array for binary.",
    { code: { type: "string" },
      paths: { type: "array", items: PATH } }, ["code"]],
  ["test_html", "Test an existing workspace HTML file in an independent browser sandbox. Create the file with write_file before testing it. Inspect console and startup errors. Optional test_code is an async JavaScript function body with document access. Throw or return false to fail; return a small JSON value to report evidence.",
    { path: PATH, test_code: TEXT }, ["path"]]
];

const TOOLS = TOOL_SPECS.map(([name, description, properties, required]) => ({
  type: "function",
  function: { name, description, parameters: {
    type: "object", properties, required, additionalProperties: false
  } }
}));

const LIBRARY_GUIDE = codingLibraries.map(({ name, purpose, scripts, modules, styles, hint }) => {
  const entry = modules
    ? `<script type="importmap">${JSON.stringify({ imports: modules })}</script>`
    : scripts.map(url => `<script src="${url}" crossorigin="anonymous"></script>`).join(" ");
  const css = (styles ?? []).map(url => `<link rel="stylesheet" href="${url}" crossorigin="anonymous">`).join(" ");
  return `${name} (${purpose}): ${entry} ${css} ${hint}`.trim();
}).join("\n");

const SYSTEM_PROMPT = [
  "You are a coding agent in a browser with a virtual workspace.",
  "Use relative workspace paths. Use glob and grep_search to find files and relevant lines; use read_file and edit for targeted changes. Use write_file to create a file or when a whole-file replacement is needed.",
  "For a new HTML application, first call write_file to create its source in the workspace. After the write succeeds, call test_html on that file. Create or locate a missing file before retrying a test.",
  "When repairing an existing HTML application, use test_html to reproduce the failure, edit its source, and retest the actual behavior. Write the final answer after the relevant tool calls and report what they verified. The user controls the separate Run window.",
  "If the browser cannot verify isolation, explain that the test did not run. Repeating the same call cannot enable isolation.",
  "In a preview, set image and media src or poster to a relative workspace path. Use workspaceFiles.url(path) for dynamic URLs and workspaceFiles.read(path) to get a Blob for other file data.",
  "Report a file as created only after the file operation succeeds.",
  "Use execute_js for calculations in a worker without a DOM or Node.js. It cannot operate a preview.",
  "There is no shell, host filesystem access or arbitrary network access.",
  "HTML can load the fixed browser libraries below directly from the listed URLs. Copy the URLs exactly without query parameters. Loading libraries requires network access in the browser, including after exporting the workspace. execute_js cannot load these libraries.",
  "Return a concise answer when the task is complete. Describe tool errors and outcomes accurately."
].join(" ") + "\n\nBrowser libraries\n" + LIBRARY_GUIDE;

// Validate local calls independently of whether the decoder used the schema.
function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function validArgument(value, schema) {
  switch (schema.type) {
  case "string": return typeof value === "string" && value.length >= (schema.minLength ?? 0);
  case "integer": return Number.isSafeInteger(value) && value >= schema.minimum;
  case "boolean": return typeof value === "boolean";
  case "array": return Array.isArray(value) && value.every(item => validArgument(item, schema.items));
  default: return false;
  }
}

function parseArguments(call) {
  const spec = TOOL_SPECS.find(([name]) => name === call.function.name);
  if (!spec) throw new Error(`Unknown coding tool: ${call.function.name}`);
  const [, , properties, required] = spec;
  const arguments_ = JSON.parse(call.function.arguments);
  if (!isObject(arguments_) || required.some(key => !Object.hasOwn(arguments_, key)))
    throw new Error("Invalid coding tool arguments.");
  for (const [key, value] of Object.entries(arguments_)) {
    if (!Object.hasOwn(properties, key) || !validArgument(value, properties[key]))
      throw new Error(`Invalid coding tool argument: ${key}.`);
  }
  return arguments_;
}

// Dispatch a validated call. Publish file changes only after mutation commits.
async function runTool(call, workspace, execution, signal) {
  signal.throwIfAborted();
  const name = call.function.name;
  const args = parseArguments(call);
  switch (name) {
  case "read_file":
    return workspace.range(args.file_path, args);
  case "glob":
    return workspace.search({ path: args.path, glob: args.pattern }, signal);
  case "grep_search":
    return workspace.search(args, signal);
  case "write_file":
  case "edit":
  case "delete_file":
  case "move_file":
  case "copy_file": {
    const result = mutateWorkspace(name, args, workspace);
    execution.filesChanged(workspace);
    return result;
  }
  case "execute_js": {
    const files = Object.fromEntries((args.paths ?? []).map(path => [pathName(path), workspace.read(path)]));
    return execution.compute(args.code, files, signal);
  }
  case "test_html":
    return execution.testHtml(workspace, args.path, args.test_code, signal);
  default:
    throw new Error("Unknown coding tool.");
  }
}

// The workspace is the single owner of validation and atomic file updates.
function mutateWorkspace(name, args, workspace) {
  switch (name) {
  case "write_file": return workspace.write(args.file_path, args.content);
  case "edit": return workspace.edit(args.file_path, args.old_string, args.new_string, args.replace_all);
  case "delete_file": return workspace.remove(args.file_path);
  default: return workspace.transfer(args.source_path, args.destination_path, name === "move_file");
  }
}

export class CodingExecutor {
  key = agentRequestId();
  #completed = new Map();

  constructor(workspace, execution) {
    this.workspace = workspace;
    this.execution = execution;
  }

  confirm(runId, callId) {
    this.#completed.delete(runId + "/" + callId);
  }

  async fulfill(client, runId, generation, descriptor, signal) {
    const identity = runId + "/" + descriptor.id;
    const route = "/runs/" + runId + "/calls/" + descriptor.id;
    const options = { executor: this.key };
    if (descriptor.reported) return;
    let report = this.#completed.get(identity);
    if (!report) {
      if (signal.aborted && !descriptor.granted) return;
      let granted = false;
      if (!descriptor.granted) {
        const claim = await client.request(route + "/claim", {
          ...options, body: { generation }
        });
        granted = (await claim.json()).granted;
      }
      if (!granted) {
        report = { unknown: true };
      } else {
        const { call_id, name, arguments: args } = descriptor.function;
        const call = { id: call_id, type: "function", function: { name, arguments: args } };
        try {
          report = { result: { ok: true,
            ...await runTool(call, this.workspace, this.execution, signal) } };
        } catch (error) {
          report = { result: { ok: false, error: String(error?.message ?? error) } };
        }
      }
      // Retain the outcome before sending it. A later attachment reports it
      // with the same grant even if the transport lost the acknowledgement.
      this.#completed.set(identity, report);
    }
    const response = await client.request(route + "/result", {
      ...options, body: { generation, ...report }
    });
    await response.json();
    this.#completed.delete(identity);
  }
}

function codingHistory(displayed) {
  return [{ type: "message", role: "system", content: SYSTEM_PROMPT },
    ...displayed.map(({ role, content }) => ({ type: "message", role, content }))];
}

export async function createCodingClient(executor, displayed, etag, settings) {
  return AgentClient.create({
    executor_key: executor.key, history: codingHistory(displayed),
    tools: TOOLS.map(({ function: definition }) => ({ type: "function", ...definition })),
    ...settings
  }, etag);
}

export function codingPrompt(prompt, workspace) {
  const uploaded = workspace.uploadedFiles();
  return uploaded.length
    ? prompt + "\n\nDropped workspace files (JSON metadata): " + JSON.stringify(uploaded)
    : prompt;
}

export async function observeCodingRun(client, run, executor, signal, output) {
  let toolName;
  let compaction = null;
  const cancel = () => {
    void client.stop(run.id).catch(error => output.onStopError?.(error));
  };
  signal.addEventListener("abort", cancel, { once: true });
  if (signal.aborted) cancel();
  try {
    const terminal = await client.follow(run, executor, async ({ type, data }) => {
      switch (type) {
      case "model.input":
        toolName = undefined;
        await output.onInput?.(data);
        break;
      case "model.phase":
        output.onProgress?.(data.phase === "prefilling" ? "Prefilling" : "Generating");
        break;
      case "response.output_item.added":
        if (data.item.type === "function_call") toolName = data.item.name;
        break;
      case "response.function_call_arguments.delta":
        output.onToolCall?.(toolName, data.delta, data.item_id);
        break;
      case "response.output_text.delta":
        output.onText?.(data.delta);
        break;
      case "vulformer.reasoning.delta":
        output.onReasoning?.(data.delta);
        break;
      case "model.finished": {
        const usage = { prompt_tokens: data.usage.input_tokens,
          completion_tokens: data.usage.output_tokens,
          reused_prompt_tokens: data.usage.reused_prompt_tokens };
        output.onFinish?.({ finish_reason: data.finish_reason, usage });
        output.onUsage?.(usage);
        break;
      }
      case "tool.call":
        output.onProgress?.(data.function.name);
        break;
      case "tool.result":
        executor.confirm(run.id, data.id);
        output.onToolResult?.(data.name, data.result);
        break;
      case "tool.unknown":
        output.onToolResult?.(data.name, { ok: false, outcome: "unknown" });
        break;
      case "compaction.completed":
        compaction = data;
        output.onPromptUsage?.({ prompt_tokens: data.prompt_tokens });
        output.onCompaction?.(data);
        break;
      case "compaction.check_input":
        await output.onPromptInput?.(data);
        break;
      case "compaction.skipped":
        compaction = { notice: data.message };
        output.onCompaction?.(compaction);
        break;
      case "run.completed":
      case "run.cancelled":
      case "run.failed":
      case "run.outcome_unknown":
        return data;
      }
    }, signal);
    if (terminal.status === "cancelled")
      throw new DOMException("The agent run was stopped.", "AbortError");
    if (terminal.status !== "completed") {
      const error = new Error(requestErrorMessage(terminal.result?.code,
        terminal.result?.message ?? "The agent could not establish the outcome of a tool operation."));
      error.code = terminal.result?.code;
      throw error;
    }
    return { ...terminal.result, compaction };
  } finally {
    signal.removeEventListener("abort", cancel);
  }
}
