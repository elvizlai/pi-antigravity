/**
 * AgyPiBridge — loopback MCP server (streamable HTTP) exposing active pi
 * tools to agy as `pi__<name>`, plus the pending-call store that correlates
 * agy's MCP calls with pi tool executions.
 *
 * Call flow (mirrors the replay flow, but executing):
 *   1. agy calls `pi__<tool>` → our HTTP handler enqueues a pending call and
 *      notifies the runtime (`onCall`), which pushes a synthetic
 *      `bridge_call` activity into the live AgyTurnController;
 *   2. the provider ends the pi turn with stopReason "toolUse" for the REAL
 *      pi tool (native cards, hooks, permissions, abort);
 *   3. pi executes the tool; the toolResult lands in context;
 *   4. the next streamAntigravity request re-attaches to the running agy
 *      turn, matches the toolResult by toolCallId, resolves the HTTP
 *      response, and agy continues in the same conversation.
 *
 * The handler never resolves directly from the HTTP side: it blocks until
 * the provider hands back the executed result, or times out (fail closed).
 */

import { createHash, randomUUID } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { ImageContent, JsonObject, TextContent } from "@earendil-works/pi-ai";
export const WRAPPER_TOOL_NAME = "antigravity";
export type AgyToolMode = "pi" | "native";

const BRIDGE_SERVER_NAME = "pi-bridge";
const BRIDGE_TOOL_PREFIX = "pi__";
/** Safety ceiling for one bridged Pi tool call; HTTP disconnect and agent_settled end dead calls immediately. */
const BRIDGE_CALL_TIMEOUT_MS = 1_800_000;

export interface BridgeToolDef {
  /** Real pi tool name (without the `pi__` prefix). */
  name: string;
  description: string;
  /** JSON schema (typebox) for the tool parameters. */
  parameters: unknown;
}

/** Shape of pi's ToolInfo the bridge selection needs. */
export interface PiToolInfo {
  name: string;
  description?: string;
  parameters?: unknown;
  sourceInfo?: { source?: string; path?: string };
  exposure?: string;
}

const DECLARABLE_PROPERTY_NAME = /^[a-zA-Z0-9_.-]{1,64}$/;

/**
 * Whether every `properties` key in `schema` at any depth satisfies provider
 * tool-declaration naming rules (`^[a-zA-Z0-9_.-]{1,64}$`). Tools with keys
 * like `$vectorSearch` or `StartTime<` would cause upstream requests to fail.
 */
export function isDeclarableToolSchema(schema: unknown): boolean {
  if (Array.isArray(schema)) {
    return schema.every(isDeclarableToolSchema);
  }
  if (typeof schema !== "object" || schema === null) {
    return true;
  }
  return Object.entries(schema).every(([key, value]) => {
    if (
      key === "properties" &&
      typeof value === "object" &&
      value !== null &&
      !Array.isArray(value)
    ) {
      return Object.entries(value).every(
        ([name, property]) =>
          DECLARABLE_PROPERTY_NAME.test(name) && isDeclarableToolSchema(property),
      );
    }
    return (
      key === "const" ||
      key === "enum" ||
      key === "default" ||
      key === "examples" ||
      isDeclarableToolSchema(value)
    );
  });
}

/**
 * Pi tool mode exposes every active Pi builtin, extension, and MCP tool
 * (with skills bridged separately as `pi__activate_skill`). Inactive and
 * hidden tools, the display-only replay wrapper, and tools with undeclarable
 * schema property names are never exposed; codemode reaches its own callable
 * tools. Native mode disables the bridge (`[]`).
 */
export function selectBridgedTools(
  tools: PiToolInfo[],
  activeNames: readonly string[],
  mode: AgyToolMode = "pi",
): BridgeToolDef[] {
  if (mode !== "pi") return [];
  const active = new Set(activeNames);
  const bridged: BridgeToolDef[] = [];
  for (const tool of tools) {
    if (!active.has(tool.name) || tool.exposure === "hidden") continue;
    if (tool.name === WRAPPER_TOOL_NAME) continue; // display-only replay wrapper
    if (!isDeclarableToolSchema(tool.parameters)) continue;
    bridged.push({
      name: tool.name,
      description: tool.description ?? "",
      parameters: tool.parameters,
    });
  }
  return bridged;
}

export interface BridgeCallResult {
  /** Strings are convenient for local diagnostics and dynamic skill tools. */
  content: string | Array<TextContent | ImageContent>;
  isError: boolean;
}

export type BridgeCallCancelReason = "disconnect" | "cancelled" | "timeout";

export interface BridgeCall {
  id: string;
  tool: string;
  args: JsonObject;
}

type PendingCall = BridgeCall & {
  mcpSession: string;
  rpcId?: number | string | null;
  resolve: (result: BridgeCallResult) => void;
  timer: NodeJS.Timeout;
  responseFlushed: Promise<void>;
};

/** A dynamically-refreshed virtual tool (one per bridged pi skill). */
interface DynamicTool {
  description: string;
  parameters: unknown;
  handler: (args: JsonObject) => Promise<BridgeCallResult>;
}

interface JsonRpcRequest {
  id?: number | string | null;
  method?: string;
  params?: {
    protocolVersion?: string;
    name?: string;
    arguments?: JsonObject;
    requestId?: number | string;
    reason?: string;
  };
}

function canonicalValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonicalValue);
  if (typeof value !== "object" || value === null) return value;
  const object = value as Record<string, unknown>;
  return Object.fromEntries(
    Object.keys(object)
      .sort()
      .map((key) => [key, canonicalValue(object[key])]),
  );
}

function canonicalJson(value: unknown): string {
  return JSON.stringify(canonicalValue(value));
}

export class AgyPiBridge {
  #tools: BridgeToolDef[] = [];
  #server: Server | undefined;
  #port = 0;
  #seq = 0;
  #pending = new Map<string, PendingCall>();
  #flushing = new Set<Promise<void>>();
  #defaultSessionId: string = randomUUID();
  /** Shared secret agy must send on every request; unset = no auth (tests). */
  #token: string | undefined;
  /** Unique descriptor-cache key; each agy process discovers its own private server. */
  readonly serverName: string;
  readonly #callTimeoutMs: number;
  readonly #callIdPrefix: string;
  /** Callback that routes a call into the live agy turn controller. Returns false or a rejection reason when unavailable. */
  #onCall: ((call: BridgeCall) => boolean | string) | undefined;
  /** Optional callback invoked when the MCP client disconnects, cancels, or times out a pending call. */
  #onCallCancelled: ((callId: string, reason: BridgeCallCancelReason) => void) | undefined;
  /** Source of the current active-tool snapshot, invoked once per provider request. */
  #toolSource: (() => BridgeToolDef[]) | undefined;
  /** Replaced wholesale on every skills refresh (activate_skill, or empty). */
  #dynamic = new Map<string, DynamicTool>();
  #catalogDigest = createHash("sha256").update("[]").digest("hex");
  #catalogRevision = 0;

  constructor(
    serverName: string = BRIDGE_SERVER_NAME,
    callTimeoutMs = BRIDGE_CALL_TIMEOUT_MS,
    callIdPrefix = "pi-bridge",
  ) {
    this.serverName = serverName;
    this.#callTimeoutMs = callTimeoutMs;
    this.#callIdPrefix = callIdPrefix;
  }

  /** Require `token` in the x-pi-bridge-token header on every request. */
  requireToken(token: string): void {
    this.#token = token;
  }

  setOnCall(onCall: (call: BridgeCall) => boolean | string): void {
    this.#onCall = onCall;
  }

  setOnCallCancelled(
    onCallCancelled?: (callId: string, reason: BridgeCallCancelReason) => void,
  ): void {
    this.#onCallCancelled = onCallCancelled;
  }

  setToolSource(toolSource: () => BridgeToolDef[]): void {
    this.#toolSource = toolSource;
  }

  /** Refresh the exposed-tool snapshot and report whether canonical content changed. */
  refreshTools(): boolean {
    this.#tools = this.#toolSource?.() ?? [];
    return this.#updateCatalogRevision();
  }

  /** Replace the exposed tool snapshot directly (used when Pi supplies a prepared loadout). */
  setTools(tools: readonly BridgeToolDef[]): boolean {
    // Ordinary Pi tool waves replay the same declarations. Avoid serializing
    // and hashing every schema again unless a declaration was replaced.
    if (
      tools.length === this.#tools.length &&
      tools.every((tool, i) => {
        const prev = this.#tools[i];
        return (
          tool.name === prev.name &&
          tool.description === prev.description &&
          tool.parameters === prev.parameters
        );
      })
    )
      return false;
    this.#tools = tools.map((tool) => ({ ...tool }));
    return this.#updateCatalogRevision();
  }

  get catalogRevision(): number {
    return this.#catalogRevision;
  }

  /** Revision-tagged MCP server name so `agy` re-fetches `tools/list` on warm `session/resume` without respawning. */
  get mcpServerName(): string {
    return `${this.serverName}-r${this.#catalogRevision}`;
  }

  /**
   * Replace the dynamic tool set (used for `pi__activate_skill`, handled
   * in-process without a pi toolUse round-trip). The whole set is swapped
   * so a missing catalog disappears from tools/list on the next refresh.
   */
  setDynamicTools(
    tools: Array<{
      name: string;
      description: string;
      parameters: unknown;
      handler: (args: JsonObject) => Promise<BridgeCallResult>;
    }>,
  ): void {
    this.#dynamic = new Map(tools.map((tool) => [tool.name, { ...tool }]));
    this.#updateCatalogRevision();
  }

  #buildMcpToolList(): Array<{
    name: string;
    description: string;
    inputSchema: unknown;
    _meta: { "antigravity/alwaysLoad": true };
  }> {
    return [
      ...this.#tools
        .filter((tool) => !this.#dynamic.has(tool.name) && isDeclarableToolSchema(tool.parameters))
        .map((tool) => ({
          name: `${BRIDGE_TOOL_PREFIX}${tool.name}`,
          description:
            tool.description || `pi tool "${tool.name}" bridged into agy by ${BRIDGE_SERVER_NAME}.`,
          inputSchema: tool.parameters,
          _meta: { "antigravity/alwaysLoad": true as const },
        })),
      ...[...this.#dynamic].map(([name, definition]) => ({
        name: `${BRIDGE_TOOL_PREFIX}${name}`,
        description: definition.description,
        inputSchema: definition.parameters,
        _meta: { "antigravity/alwaysLoad": true as const },
      })),
    ];
  }

  #updateCatalogRevision(): boolean {
    const catalog = this.#buildMcpToolList().sort((a, b) => a.name.localeCompare(b.name));
    const digest = createHash("sha256").update(canonicalJson(catalog)).digest("hex");
    if (digest === this.#catalogDigest) return false;
    this.#catalogDigest = digest;
    this.#catalogRevision += 1;
    return true;
  }

  get url(): string | undefined {
    return this.#server ? `http://127.0.0.1:${this.#port}/mcp` : undefined;
  }

  get running(): boolean {
    return this.#server !== undefined;
  }

  get pendingCount(): number {
    return this.#pending.size;
  }

  get pendingCallIds(): string[] {
    return [...this.#pending.keys()];
  }

  hasPendingCall(callId: string): boolean {
    return this.#pending.has(callId);
  }

  start(): Promise<void> {
    if (this.#server) return Promise.resolve();
    const server = createServer((req, res) => this.#handleHttp(req, res));
    this.#server = server;
    return new Promise((resolve, reject) => {
      const onError = (error: Error) => {
        // A failed listen must not leave the bridge marked as running.
        this.#server = undefined;
        reject(error);
      };
      server.once("error", onError);
      server.listen(0, "127.0.0.1", () => {
        server.off("error", onError);
        const addr = server.address();
        if (addr && typeof addr === "object") this.#port = addr.port;
        resolve();
      });
    });
  }

  #trackFlush(promise: Promise<void>): void {
    this.#flushing.add(promise);
    void promise.finally(() => {
      this.#flushing.delete(promise);
    });
  }

  /** Fail all pending calls and stop listening. */
  async close(): Promise<void> {
    const server = this.#server;
    if (!server) return;
    this.#server = undefined;
    this.#port = 0;
    for (const pending of this.#pending.values()) {
      clearTimeout(pending.timer);
      this.#trackFlush(pending.responseFlushed);
      pending.resolve({
        content: "antigravity: pi session shut down while the tool call was pending.",
        isError: true,
      });
    }
    this.#pending.clear();
    const closed = new Promise<void>((resolve) => {
      server.close(() => resolve());
    });
    server.closeIdleConnections();
    if (this.#flushing.size > 0) {
      let timer: ReturnType<typeof setTimeout> | undefined;
      await Promise.race([
        this.flushResponses(),
        new Promise<void>((resolve) => {
          timer = setTimeout(resolve, 250);
          timer.unref?.();
        }),
      ]).finally(() => {
        if (timer) clearTimeout(timer);
      });
    }
    server.closeAllConnections();
    await closed;
  }

  /** Hand the executed pi tool result back to the waiting agy MCP call. */
  resolveCall(callId: string, result: BridgeCallResult): boolean {
    const pending = this.#pending.get(callId);
    if (!pending) return false;
    this.#pending.delete(callId);
    clearTimeout(pending.timer);
    this.#trackFlush(pending.responseFlushed);
    pending.resolve(result);
    return true;
  }

  /** Resolve any still-pending bridged tool calls with an error so waiting agy turns unblock. */
  cancelPendingCalls(reason = "antigravity: turn ended while the tool call was pending."): number {
    let cancelled = 0;
    for (const id of [...this.#pending.keys()]) {
      if (this.resolveCall(id, { content: reason, isError: true })) {
        cancelled += 1;
      }
    }
    return cancelled;
  }

  /** Wait until all HTTP responses for resolved/cancelled bridge calls have been flushed. */
  flushResponses(): Promise<void> {
    if (this.#flushing.size === 0) return Promise.resolve();
    return Promise.all([...this.#flushing]).then(() => {});
  }

  // --- HTTP / JSON-RPC -----------------------------------------------------

  #handleHttp(req: IncomingMessage, res: ServerResponse): void {
    if (this.#token !== undefined && req.headers["x-pi-bridge-token"] !== this.#token) {
      res.writeHead(403, { "content-type": "application/json" });
      res.end(JSON.stringify({ jsonrpc: "2.0", error: { code: -32000, message: "Forbidden" } }));
      return;
    }
    if (req.method === "DELETE") {
      res.writeHead(204);
      res.end();
      return;
    }
    if (req.method !== "POST") {
      res.writeHead(405, { "content-type": "application/json" });
      res.end(
        JSON.stringify({ jsonrpc: "2.0", error: { code: -32000, message: "Method not allowed" } }),
      );
      return;
    }
    const chunks: Buffer[] = [];
    let aborted = false;
    const disconnect = new AbortController();
    res.once("close", () => {
      if (!res.writableEnded) disconnect.abort();
    });
    res.on("error", () => {
      disconnect.abort();
    });
    req.on("error", () => {
      aborted = true;
      disconnect.abort();
    });
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => {
      if (aborted || disconnect.signal.aborted) return;
      let rpc: JsonRpcRequest;
      try {
        rpc = JSON.parse(Buffer.concat(chunks).toString("utf-8")) as JsonRpcRequest;
      } catch {
        if (!res.writableEnded && !res.destroyed) {
          res.writeHead(400, { "content-type": "application/json" });
          res.end(
            JSON.stringify({ jsonrpc: "2.0", error: { code: -32700, message: "Parse error" } }),
          );
        }
        return;
      }
      const rawHeader = req.headers["mcp-session-id"];
      const headerSession =
        (Array.isArray(rawHeader) ? rawHeader[0] : rawHeader)?.trim() || undefined;
      let markResponseFlushed!: () => void;
      const responseFlushed = new Promise<void>((resolve) => {
        markResponseFlushed = resolve;
      });
      res.once("close", markResponseFlushed);
      void this.#handleRpc(rpc, disconnect.signal, headerSession, responseFlushed).then(
        ({ response, sessionId }) => {
          if (res.writableEnded || res.destroyed) {
            markResponseFlushed();
            return;
          }
          const closingHeader = !this.#server ? { connection: "close" } : undefined;
          if (!response) {
            // Notification: no body per the streamable HTTP spec.
            res.writeHead(202, closingHeader);
            res.end(markResponseFlushed);
            return;
          }
          res.writeHead(200, {
            "content-type": "application/json",
            "mcp-session-id": sessionId,
            ...closingHeader,
          });
          res.end(JSON.stringify(response), markResponseFlushed);
        },
        () => {
          if (res.writableEnded || res.destroyed) {
            markResponseFlushed();
            return;
          }
          res.writeHead(500, {
            "content-type": "application/json",
            ...(!this.#server ? { connection: "close" } : undefined),
          });
          res.end(
            JSON.stringify({ jsonrpc: "2.0", error: { code: -32603, message: "Internal error" } }),
            markResponseFlushed,
          );
        },
      );
    });
  }

  async #handleRpc(
    rpc: JsonRpcRequest,
    signal?: AbortSignal,
    headerSession?: string,
    responseFlushed?: Promise<void>,
  ): Promise<{ response?: Record<string, unknown>; sessionId: string }> {
    const base = { jsonrpc: "2.0", id: rpc.id ?? null };
    if (rpc.method === "initialize") {
      return {
        sessionId: randomUUID(),
        response: {
          ...base,
          result: {
            protocolVersion: rpc.params?.protocolVersion ?? "2024-11-05",
            capabilities: { tools: {} },
            serverInfo: { name: this.serverName, version: "1.0.0" },
          },
        },
      };
    }
    const sessionId = headerSession ?? this.#defaultSessionId;
    switch (rpc.method) {
      case "notifications/initialized":
        return { sessionId }; // notification — 202, no body
      case "notifications/cancelled": {
        const requestId = rpc.params?.requestId;
        if (typeof requestId === "string" || typeof requestId === "number") {
          for (const [id, pending] of this.#pending) {
            if (pending.mcpSession === sessionId && pending.rpcId === requestId) {
              this.#pending.delete(id);
              clearTimeout(pending.timer);
              this.#trackFlush(pending.responseFlushed);
              pending.resolve({
                content: `antigravity: client cancelled pi tool "${pending.tool}" while pending.`,
                isError: true,
              });
              this.#onCallCancelled?.(id, "cancelled");
            }
          }
        }
        return { sessionId }; // notification — 202, no body
      }
      case "tools/list": {
        return {
          sessionId,
          response: {
            ...base,
            result: {
              tools: this.#buildMcpToolList(),
            },
          },
        };
      }
      case "tools/call": {
        const name = rpc.params?.name ?? "";
        const args = rpc.params?.arguments ?? {};
        const result = await this.#routeCall(
          name,
          args,
          signal,
          rpc.id,
          sessionId,
          responseFlushed,
        );
        return {
          sessionId,
          response: {
            ...base,
            result: {
              content:
                typeof result.content === "string"
                  ? [{ type: "text", text: result.content }]
                  : result.content,
              isError: result.isError,
            },
          },
        };
      }
      default:
        if (rpc.id === undefined) {
          return { sessionId }; // JSON-RPC 2.0 notifications (e.g. notifications/roots/list_changed)
        }
        return {
          sessionId,
          response: {
            ...base,
            error: { code: -32601, message: `Method not found: ${rpc.method}` },
          },
        };
    }
  }

  /**
   * Route one `pi__<tool>` invocation into the live agy turn and wait for pi
   * to execute it. Fails closed: no active turn, unknown tool, or timeout
   * all produce an isError result rather than hanging agy.
   */
  async #routeCall(
    mcpName: string,
    args: JsonObject,
    signal?: AbortSignal,
    rpcId?: number | string | null,
    mcpSession = this.#defaultSessionId,
    responseFlushed?: Promise<void>,
  ): Promise<BridgeCallResult> {
    if (!mcpName.startsWith(BRIDGE_TOOL_PREFIX)) {
      return {
        content: `antigravity: unknown tool "${mcpName}" — only ${BRIDGE_TOOL_PREFIX}* bridge tools exist.`,
        isError: true,
      };
    }
    const tool = mcpName.slice(BRIDGE_TOOL_PREFIX.length);
    const dynamic = this.#dynamic.get(tool);
    if (dynamic) return dynamic.handler(args);
    if (this.#tools.some((def) => def.name === tool)) {
      return this.#routeToPiTool(tool, args, signal, rpcId, mcpSession, responseFlushed);
    }
    return { content: `antigravity: tool "${tool}" is not currently active in pi.`, isError: true };
  }

  async #routeToPiTool(
    tool: string,
    args: JsonObject,
    signal?: AbortSignal,
    rpcId?: number | string | null,
    mcpSession = this.#defaultSessionId,
    responseFlushed: Promise<void> = Promise.resolve(),
  ): Promise<BridgeCallResult> {
    if (signal?.aborted) {
      return {
        content: `antigravity: client disconnected before pi tool "${tool}" started.`,
        isError: true,
      };
    }
    const id = `${this.#callIdPrefix}-${++this.#seq}`;
    const routed = this.#onCall?.({ id, tool, args });
    if (routed !== true) {
      return {
        content:
          typeof routed === "string" && routed.trim().length > 0
            ? routed
            : "antigravity: no active agy turn to route the tool call into.",
        isError: true,
      };
    }
    return new Promise<BridgeCallResult>((resolve) => {
      const onDisconnect = () => {
        const current = this.#pending.get(id);
        if (!current) return;
        this.#pending.delete(id);
        clearTimeout(current.timer);
        this.#trackFlush(current.responseFlushed);
        resolve({
          content: `antigravity: client disconnected while pi tool "${tool}" was pending.`,
          isError: true,
        });
        this.#onCallCancelled?.(id, "disconnect");
      };
      const pending: PendingCall = {
        id,
        mcpSession,
        rpcId,
        tool,
        args,
        responseFlushed,
        resolve: (result) => {
          signal?.removeEventListener("abort", onDisconnect);
          resolve(result);
        },
        timer: setTimeout(() => {
          this.#pending.delete(id);
          signal?.removeEventListener("abort", onDisconnect);
          this.#trackFlush(responseFlushed);
          resolve({
            content: `antigravity: pi tool "${tool}" did not return within ${Math.round(this.#callTimeoutMs / 1000)}s.`,
            isError: true,
          });
          this.#onCallCancelled?.(id, "timeout");
        }, this.#callTimeoutMs),
      };
      pending.timer.unref?.();
      this.#pending.set(id, pending);
      signal?.addEventListener("abort", onDisconnect, { once: true });
      if (signal?.aborted) onDisconnect();
    });
  }
}
