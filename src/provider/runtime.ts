import { randomUUID } from "node:crypto";
import type { JsonObject, TranscriptContext } from "@earendil-works/pi-ai";
import { checkAgyBinary } from "../acp/binary.ts";
import {
  type AcpContentBlock,
  type AcpHttpMcpServer,
  type AcpInitializeResult,
  AcpRequestStallError,
  type AcpRpcCallOptions,
  type AcpSessionResult,
  AgyAcpClient,
  type AgyAcpClientOptions,
  isAcpInvalidParamsError,
  isAcpSessionNotFoundError,
} from "../acp/client.ts";
import {
  type AgyActivity,
  type AgyToolView,
  acpUpdateToActivity,
  isBridgedMcpTool,
  normalizeAcpPromptUsage,
} from "../acp/events.ts";
import {
  type AgyAcpConfigOption,
  type AgyExecutionMode,
  extractAcpConfigOption,
  resolveAcpExecutionMode,
  resolveAcpThoughtLevel,
} from "../acp/models.ts";
import {
  type AgyQuotaNotice,
  AgyQuotaTurnTracker,
  classifyAgyApiError,
  isAgyQuotaError,
  isStaleAgyModelCatalogError,
  isTransientAgyNotFoundError,
} from "../acp/quota.ts";
import { isAbortError, makeAbortError } from "../acp/shared.ts";
import {
  createAuxiliaryToolsAgent,
  createPiToolsAgent,
  createToollessAgent,
  type PiToolsAgentHandle,
  resolveAgyChildEnv,
} from "../bridge/agent-files.ts";
import { AgyPiBridge, type BridgeCall, type BridgeToolDef } from "../bridge/server.ts";
import {
  BACKGROUND_ACP_TOOL_MESSAGE,
  type BridgedToolMediaBatch,
  type BridgedToolMediaItem,
  buildSeededSessionPrompt,
  buildToolMediaContinuationPrompt,
  collectTurnToolResults,
  extractTrailingSystemPromptUpdate,
  isContinuationAfterToolUse,
  prependSystemContext,
  RETRY_AFTER_TOOL_CONTINUATION_PROMPT,
  splitToolResultMedia,
} from "./prompt.ts";
import { AgyWorkingStatusTracker } from "./render.ts";
import type { AgyToolMode } from "./settings.ts";
import {
  type AgyConversationState,
  type AgyForkSource,
  resolveAgyBranchState,
  resolveInTurnBranchState,
  type SessionEntryLike,
} from "./state.ts";
import { AgyTurnController } from "./turn.ts";

export const DEFAULT_FIRST_RESPONSE_TIMEOUT_MS = 120_000;
const DEFAULT_CANCEL_GRACE_MS = 5_000;
const DEFAULT_BRIDGED_TOOL_ACK_TIMEOUT_MS = 500;
const DEFAULT_SIBLING_TOOL_SETTLE_MS = 50;

/**
 * Quota exhaustion error (`"quota exceeded"` matches `@earendil-works/pi-ai`
 * `NON_RETRYABLE_PROVIDER_LIMIT_ERROR_PATTERN`, so Pi stops immediately with 0 retries).
 */
export class AgyQuotaError extends Error {
  readonly resetsIn?: string;
  readonly notice?: AgyQuotaNotice;

  constructor(message: string, options?: { resetsIn?: string; notice?: AgyQuotaNotice }) {
    const body = message.trim() || "Antigravity account quota has been reached.";
    const formatted = /quota exceeded/i.test(body) ? body : `Antigravity quota exceeded: ${body}`;
    super(formatted);
    this.name = "AgyQuotaError";
    this.resetsIn = options?.resetsIn ?? options?.notice?.resetsIn;
    this.notice = options?.notice;
  }
}

/**
 * First-event watchdog error: avoids `"timed out"` / `"timeout"` so Pi does not
 * stack extra 120s retries on top of `agy`'s own internal backoff window. Fast
 * transient RPC/transport errors (e.g. `503` / `ECONNRESET`) still route to Pi's
 * native `autoRetry` (`maxRetries: 3`).
 */
export class AgyFirstResponseTimeoutError extends Error {
  readonly timeoutMs: number;

  constructor(timeoutMs: number) {
    const seconds = Math.max(1, Math.round(timeoutMs / 1000));
    super(
      `antigravity: no initial ACP response from agy within ${seconds}s — cancelled stalled turn`,
    );
    this.name = "AgyFirstResponseTimeoutError";
    this.timeoutMs = timeoutMs;
  }
}

export interface AgyAcpClientLike {
  readonly isAlive: boolean;
  initialize(options?: AcpRpcCallOptions): Promise<AcpInitializeResult>;
  newSession(options: {
    cwd: string;
    mcpServers?: readonly AcpHttpMcpServer[];
    signal?: AbortSignal;
    timeoutMs?: number;
  }): Promise<AcpSessionResult>;
  resumeSession(options: {
    sessionId: string;
    cwd: string;
    mcpServers?: readonly AcpHttpMcpServer[];
    signal?: AbortSignal;
    timeoutMs?: number;
  }): Promise<AcpSessionResult>;
  forkSession?(options: {
    sessionId: string;
    cwd: string;
    mcpServers?: readonly AcpHttpMcpServer[];
    messageId?: string;
    signal?: AbortSignal;
    timeoutMs?: number;
  }): Promise<AcpSessionResult>;
  setConfigOption(
    sessionId: string,
    configId: string,
    value: string,
    options?: AcpRpcCallOptions,
  ): Promise<{ configOptions?: AgyAcpConfigOption[] }>;
  cancelSession(sessionId: string): void;
  closeSession?(sessionId: string, options?: AcpRpcCallOptions): Promise<void>;
  prompt(
    sessionId: string,
    blocks: readonly AcpContentBlock[],
    options?: {
      signal?: AbortSignal;
      cancelGraceMs?: number;
      onUpdate?: (update: Record<string, unknown>) => void;
    },
  ): Promise<{ stopReason: string; usage?: unknown }>;
  dispose(graceMs?: number): Promise<void>;
}

export interface AgyRuntimeDeps {
  cwd: string;
  bridge?: AgyPiBridge;
  bridgeToken?: string;
  getToolMode?: () => AgyToolMode;
  getExecutionMode?: () => AgyExecutionMode;
  isHostHindsightActive?: () => boolean;
  sandbox?: boolean;
  extraDirs?: readonly string[];
  binaryPath?: string;
  agentsDir?: string;
  firstResponseTimeoutMs?: number;
  cancelGraceMs?: number;
  bridgedToolAckTimeoutMs?: number;
  siblingToolSettleMs?: number;
  ensureBridge?: () => Promise<boolean>;
  checkBinary?: (
    binaryPath?: string,
    signal?: AbortSignal,
  ) => Promise<{ binary: string; version: string }>;
  createClient?: (options: AgyAcpClientOptions) => AgyAcpClientLike;
  onPersistedState?: (state: AgyConversationState) => void;
  onWorkingStatus?: (message: string | undefined) => void;
}

export interface StartTurnParams {
  modelId: string;
  effort?: string;
  executionMode?: AgyExecutionMode;
  prompt: AcpContentBlock[];
  promptReplaced?: boolean;
  allowImages?: boolean;
  systemPromptAppend?: string;
  tools?: readonly BridgeToolDef[];
  messages: TranscriptContext["messages"];
  sessionId: string;
  branchEntries: readonly SessionEntryLike[];
  allEntries?: readonly SessionEntryLike[];
  getBranchEntries?: () => readonly SessionEntryLike[];
  getAllEntries?: () => readonly SessionEntryLike[];
  env?: Record<string, string>;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface AgyWarmupForkOptions {
  piSessionId: string;
  source: AgyForkSource;
  onForked?: (state: AgyConversationState) => void;
}

export interface StartEphemeralTurnParams {
  modelId: string;
  effort?: string;
  prompt: AcpContentBlock[];
  systemPromptAppend?: string;
  env?: Record<string, string>;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface StartAuxiliaryTurnParams {
  modelId: string;
  effort?: string;
  prompt: AcpContentBlock[];
  systemPromptAppend?: string;
  tools: readonly BridgeToolDef[];
  messages: TranscriptContext["messages"];
  env?: Record<string, string>;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface TurnSessionHandle {
  controller: AgyTurnController;
  signalTurnAbort: () => void;
  onConsumed?: () => void;
}

interface AuxiliaryTurn {
  controller: AgyTurnController;
  bridge: AgyPiBridge;
  requestAbort: () => void;
  cleanup: () => Promise<void>;
  promptDone: boolean;
}

interface ActiveTurn {
  controller: AgyTurnController;
  client: AgyAcpClientLike;
  sessionId: string;
  piSessionId: string;
  bridgeCallLabels: Map<string, string>;
  pendingToolMediaBatches: BridgedToolMediaBatch[];
  noteFirstResponse: () => void;
  isFirstResponseSeen?: () => boolean;
  noteBridgeCall: () => void;
  requestAbort: () => void;
  done: Promise<void>;
  getActiveAcpToolIds: () => Set<string>;
  hasActiveAcpTools: () => boolean;
  waitForBridgedToolsAck: (timeoutMs: number, signal?: AbortSignal) => Promise<boolean>;
  waitForSiblingToolSettle: (settleMs: number, signal?: AbortSignal) => Promise<void>;
}

/**
 * Classify terminal ACP `stopReason` values that represent incomplete or failed
 * turns rather than normal completion. Keep messages free of retryable transport
 * keywords so deterministic protocol stops fail fast with 0 retries.
 */
function classifyAcpStopReasonFailure(stopReason: string): string | undefined {
  switch (stopReason) {
    case "end_turn":
    case "max_tokens":
    case "cancelled":
      return undefined;
    case "max_turn_requests":
      return "Antigravity ACP turn stopped early: agent reached max_turn_requests limit.";
    case "refusal":
      return "Antigravity ACP model refused the request (stopReason: refusal).";
    case "error":
      return "Antigravity ACP turn failed with stopReason: error.";
    default:
      return `Antigravity ACP turn ended with unexpected stopReason: ${stopReason}.`;
  }
}

function stableEnvFingerprint(env: Record<string, string> | undefined): string {
  if (!env) return "";
  const entries = Object.entries(env).sort(([a], [b]) => a.localeCompare(b));
  return JSON.stringify(entries);
}

function buildBridgeMcpServer(name: string, url: string, token: string): AcpHttpMcpServer {
  return {
    type: "http",
    name,
    url,
    headers: token ? [{ name: "x-pi-bridge-token", value: token }] : [],
    _meta: { antigravity: { forceAllToolsEager: true } },
  };
}

function extractBridgeCallLabel(args: JsonObject): string | undefined {
  for (const key of ["path", "file_path", "filePath", "url", "uri"]) {
    const value = args[key];
    if (typeof value === "string" && value.trim().length > 0) {
      return value.trim();
    }
  }
  return undefined;
}

function isFatalSessionSetupError(
  err: unknown,
  signal: AbortSignal | undefined,
  client: AgyAcpClientLike,
): boolean {
  return (
    Boolean(signal?.aborted) ||
    isAbortError(err) ||
    err instanceof AcpRequestStallError ||
    !client.isAlive
  );
}

function computeEffectiveTimeoutMs(
  requestedTimeoutMs: number | undefined,
  baseTimeoutMs = DEFAULT_FIRST_RESPONSE_TIMEOUT_MS,
): number {
  return typeof requestedTimeoutMs === "number" && requestedTimeoutMs > 0
    ? Math.min(requestedTimeoutMs, baseTimeoutMs)
    : baseTimeoutMs;
}

function mapSessionSetupError(
  err: unknown,
  effectiveTimeoutMs: number,
  signal?: AbortSignal,
): Error {
  if (signal?.aborted || isAbortError(err)) {
    return makeAbortError("Antigravity turn aborted.");
  }
  if (err instanceof AcpRequestStallError) {
    return new AgyFirstResponseTimeoutError(effectiveTimeoutMs);
  }
  if (err instanceof Error && isAgyQuotaError(err.message)) {
    return new AgyQuotaError(err.message);
  }
  return err instanceof Error ? err : new Error(String(err));
}

type AgyToolActivity = Exclude<
  AgyActivity,
  { type: "context_usage" | "thinking_delta" | "text_delta" }
>;

interface TurnGuard {
  controller: AgyTurnController;
  acpTools: Map<string, AgyToolView>;
  quotaTracker: AgyQuotaTurnTracker;
  promptAbort: AbortController;
  noteFirstResponse: () => void;
  isFirstResponseSeen: () => boolean;
  isTimedOut: () => boolean;
  armWatchdog: (remainingWatchdogMs: number, onTimeout: () => void) => void;
  disarm: () => void;
  requestAbort: () => void;
}

/**
 * Owns the persistent `agy acp` child process, session/resume lifecycle, config
 * synchronization (`mode -> model -> thought_level`), bridged MCP wave loop,
 * quota detection, and single-attempt first-response stall timeout.
 *
 * Implements zero custom retry loops; transient failures surface cleanly as
 * `AgyFirstResponseTimeoutError` / transport errors for Pi's native retry loop.
 */
export class AgyRuntime {
  readonly #deps: AgyRuntimeDeps;
  #client: AgyAcpClientLike | undefined;
  #clientFingerprint: string | undefined;
  #pendingDispose: Promise<void> | undefined;
  #activeWarmup: Promise<void> | undefined;
  #warmupAbort: AbortController | undefined;
  #agentHandle: PiToolsAgentHandle | undefined;
  #ephemeralAgentHandle: PiToolsAgentHandle | undefined;
  #agentKey: string | undefined;
  #conversationId: string | undefined;
  #piSessionId: string | undefined;
  #openedOnClient: string | undefined;
  #mcpLoadedCatalogRevision: number | undefined;
  #configOptions: AgyAcpConfigOption[] | undefined;
  #turns = 0;
  #failedResumeIds = new Set<string>();
  #failedForkKeys = new Set<string>();
  #forkedFromKey: string | undefined;
  #skipHistorySeed = false;
  #lastQuotaError: string | undefined;
  #activeTurn: ActiveTurn | undefined;
  #auxTurns = new Set<AuxiliaryTurn>();
  #stagedToolMedia = new Map<string, BridgedToolMediaItem[]>();
  #inTurnContinuation:
    | { piSessionId: string; conversationId: string; owner?: ActiveTurn }
    | undefined;

  constructor(deps: AgyRuntimeDeps) {
    this.#deps = deps;
    this.#deps.bridge?.setOnCall((call) => this.#handleBridgeCall(call));
  }

  get conversationId(): string | undefined {
    return this.#conversationId;
  }

  get lastQuotaError(): string | undefined {
    return this.#lastQuotaError;
  }

  get isConnected(): boolean {
    return Boolean(this.#client?.isAlive);
  }

  get toolMode(): AgyToolMode {
    return this.#deps.getToolMode?.() ?? "pi";
  }

  hasPendingBridgeCall(callId: string): boolean {
    return Boolean(this.#deps.bridge?.hasPendingCall(callId));
  }

  stageToolMedia(callId: string, item: BridgedToolMediaItem): boolean {
    if (!this.hasPendingBridgeCall(callId)) return false;
    const existing = this.#stagedToolMedia.get(callId);
    if (existing) {
      existing.push(item);
    } else {
      this.#stagedToolMedia.set(callId, [item]);
    }
    return true;
  }

  async resetConversation(): Promise<void> {
    if (this.#activeTurn) {
      this.#activeTurn.requestAbort();
    }
    this.#stagedToolMedia.clear();
    this.#inTurnContinuation = undefined;
    this.#conversationId = undefined;
    this.#piSessionId = undefined;
    this.#openedOnClient = undefined;
    this.#mcpLoadedCatalogRevision = undefined;
    this.#configOptions = undefined;
    this.#turns = 0;
    this.#failedResumeIds.clear();
    this.#failedForkKeys.clear();
    this.#forkedFromKey = undefined;
    this.#skipHistorySeed = false;
    this.#lastQuotaError = undefined;
    await this.dispose();
  }

  /**
   * Drop the active ACP conversation binding (e.g. after `/compact`) while
   * keeping the initialized `agy acp` worker process warm for the next turn.
   */
  async invalidateConversation(): Promise<void> {
    this.#stagedToolMedia.clear();
    this.#inTurnContinuation = undefined;
    const active = this.#activeTurn;
    if (active) {
      await this.#interruptActiveTurn(active);
    }
    if (this.#openedOnClient && this.#client?.isAlive) {
      await this.#client.closeSession?.(this.#openedOnClient).catch(() => {});
    }
    this.#conversationId = undefined;
    this.#openedOnClient = undefined;
    this.#configOptions = undefined;
    this.#turns = 0;
    this.#failedResumeIds.clear();
    this.#failedForkKeys.clear();
    this.#forkedFromKey = undefined;
    this.#skipHistorySeed = false;
  }

  async dispose(): Promise<void> {
    this.#stagedToolMedia.clear();
    this.#inTurnContinuation = undefined;
    this.#warmupAbort?.abort();
    this.#warmupAbort = undefined;
    if (this.#activeWarmup) {
      await this.#activeWarmup.catch(() => {});
    }
    const active = this.#activeTurn;
    this.#activeTurn = undefined;
    if (active) {
      active.requestAbort();
      this.#deps.onWorkingStatus?.(undefined);
    }
    const auxList = [...this.#auxTurns];
    this.#auxTurns.clear();
    for (const aux of auxList) {
      aux.requestAbort();
    }
    await Promise.all([
      this.#disposeClient(),
      this.#removeAgentFile(),
      ...auxList.map((aux) => aux.cleanup().catch(() => {})),
    ]);
  }

  async #runWarmup(
    externalSignal: AbortSignal | undefined,
    fn: (signal: AbortSignal) => Promise<void>,
  ): Promise<void> {
    const abort = new AbortController();
    this.#warmupAbort = abort;
    const onAbort = () => abort.abort();
    if (externalSignal) {
      if (externalSignal.aborted) {
        abort.abort();
      } else {
        externalSignal.addEventListener("abort", onAbort, { once: true });
      }
    }
    const timeoutMs = this.#deps.firstResponseTimeoutMs ?? DEFAULT_FIRST_RESPONSE_TIMEOUT_MS;
    const timer =
      timeoutMs > 0
        ? setTimeout(() => {
            abort.abort();
          }, timeoutMs)
        : undefined;
    timer?.unref?.();
    const task = fn(abort.signal).finally(() => {
      if (timer) clearTimeout(timer);
      externalSignal?.removeEventListener("abort", onAbort);
      if (this.#warmupAbort === abort) {
        this.#warmupAbort = undefined;
      }
      if (this.#activeWarmup === task) {
        this.#activeWarmup = undefined;
      }
    });
    this.#activeWarmup = task;
    await task;
  }

  clearSettledTurn(): void {
    if (this.#activeTurn?.controller.isSettled) {
      this.#activeTurn = undefined;
    }
  }

  /** Pre-start and initialize `agy acp` + bridge agent without creating an empty ACP conversation. */
  async warmupClient(params?: {
    env?: Record<string, string>;
    signal?: AbortSignal;
    fork?: AgyWarmupForkOptions;
  }): Promise<void> {
    this.clearSettledTurn();
    if (this.#activeTurn) return;
    if (this.#activeWarmup) {
      await this.#activeWarmup.catch(() => {});
    }
    if (params?.signal?.aborted || this.#activeTurn) return;
    await this.#runWarmup(params?.signal, async (signal) => {
      if (signal.aborted || this.#activeTurn) return;
      const toolMode = this.#deps.getToolMode?.() ?? "pi";
      const { agentName, mcpServers } = await this.#ensurePiToolsAgent(toolMode);
      if (signal.aborted || this.#activeTurn) return;
      const catalogRevision = mcpServers.length > 0 ? (this.#deps.bridge?.catalogRevision ?? 0) : 0;
      const timeoutMs = this.#deps.firstResponseTimeoutMs ?? DEFAULT_FIRST_RESPONSE_TIMEOUT_MS;
      const client = await this.#ensureClient({
        agentName,
        mcpServers,
        catalogRevision,
        env: params?.env,
        signal,
        timeoutMs,
      });
      if (
        !params?.fork ||
        signal.aborted ||
        this.#activeTurn ||
        this.#conversationId ||
        !client.forkSession
      ) {
        return;
      }
      const { piSessionId, source, onForked } = params.fork;
      try {
        if (mcpServers.length > 0) this.#mcpLoadedCatalogRevision = catalogRevision;
        const forked = await client.forkSession({
          sessionId: source.conversationId,
          cwd: this.#deps.cwd,
          mcpServers,
          ...(source.messageId ? { messageId: source.messageId } : {}),
          signal,
          timeoutMs,
        });
        if (signal.aborted || this.#activeTurn) {
          await client.closeSession?.(forked.sessionId).catch(() => {});
          return;
        }
        this.#conversationId = forked.sessionId;
        this.#piSessionId = piSessionId;
        this.#openedOnClient = forked.sessionId;
        this.#configOptions = forked.configOptions;
        this.#turns = source.turns;
        this.#skipHistorySeed = false;
        this.#failedResumeIds.clear();
        this.#failedForkKeys.clear();
        this.#forkedFromKey = undefined;
        onForked?.({
          version: 1,
          kind: "conversation",
          sessionId: piSessionId,
          conversationId: forked.sessionId,
          cwd: this.#deps.cwd,
          turns: source.turns,
          ...(source.messageId ? { lastMessageId: source.messageId } : {}),
        });
      } catch (err) {
        if (isFatalSessionSetupError(err, signal, client)) {
          await this.#disposeClient(50);
        }
      }
    });
  }

  #handleBridgeCall(call: BridgeCall): boolean {
    const active = this.#activeTurn;
    if (!active || active.controller.isSettled) return false;
    active.noteFirstResponse();
    active.noteBridgeCall();
    const label = extractBridgeCallLabel(call.args);
    if (label) {
      active.bridgeCallLabels.set(call.id, label);
    }
    active.controller.pushActivity({
      type: "bridge_call",
      callId: call.id,
      name: call.tool,
      args: call.args,
    });
    return true;
  }

  async #disposeClient(graceMs = 2_500): Promise<void> {
    const client = this.#client;
    this.#client = undefined;
    this.#clientFingerprint = undefined;
    this.#openedOnClient = undefined;
    this.#mcpLoadedCatalogRevision = undefined;
    this.#configOptions = undefined;
    if (this.#pendingDispose) {
      await this.#pendingDispose.catch(() => {});
    }
    if (!client) return;
    const task = client.dispose(graceMs).catch(() => {});
    this.#pendingDispose = task;
    try {
      await task;
    } finally {
      if (this.#pendingDispose === task) {
        this.#pendingDispose = undefined;
      }
    }
  }

  async #removeAgentFile(): Promise<void> {
    const handle = this.#agentHandle;
    const ephemeralHandle = this.#ephemeralAgentHandle;
    this.#agentHandle = undefined;
    this.#ephemeralAgentHandle = undefined;
    this.#agentKey = undefined;
    await Promise.all([
      handle?.remove().catch(() => {}),
      ephemeralHandle?.remove().catch(() => {}),
    ]);
  }

  async #ensurePiToolsAgent(
    toolMode: AgyToolMode,
  ): Promise<{ agentName?: string; bridgeServerName?: string; mcpServers: AcpHttpMcpServer[] }> {
    const bridge = this.#deps.bridge;
    if (toolMode !== "pi" || !bridge) {
      await this.#removeAgentFile();
      return { mcpServers: [] };
    }

    const ready = this.#deps.ensureBridge ? await this.#deps.ensureBridge() : bridge.running;
    if (!ready || !bridge.url) {
      await this.#removeAgentFile();
      return { mcpServers: [] };
    }

    const token = this.#deps.bridgeToken ?? "";
    const mcpServers: AcpHttpMcpServer[] = [
      buildBridgeMcpServer(bridge.serverName, bridge.url, token),
    ];

    const desiredKey = bridge.serverName;
    if (this.#agentHandle && this.#agentKey === desiredKey) {
      return {
        agentName: this.#agentHandle.agentName,
        bridgeServerName: bridge.serverName,
        mcpServers,
      };
    }

    await this.#removeAgentFile();
    const handle = createPiToolsAgent(
      { serverName: bridge.serverName },
      { agentsDir: this.#deps.agentsDir },
    );
    await handle.write();
    this.#agentHandle = handle;
    this.#agentKey = desiredKey;
    return {
      agentName: handle.agentName,
      bridgeServerName: bridge.serverName,
      mcpServers,
    };
  }

  async #ensureClient(params: {
    agentName?: string;
    mcpServers?: readonly AcpHttpMcpServer[];
    catalogRevision?: number;
    env?: Record<string, string>;
    signal?: AbortSignal;
    timeoutMs?: number;
  }): Promise<AgyAcpClientLike> {
    if (this.#pendingDispose) {
      await this.#pendingDispose.catch(() => {});
    }

    const effectiveEnv = resolveAgyChildEnv({
      hostHindsightActive: this.#deps.isHostHindsightActive?.(),
      env: params.env,
    });

    const fingerprint = JSON.stringify({
      agentName: params.agentName ?? "",
      bridgeUrl: params.mcpServers?.[0]?.url ?? "",
      sandbox: Boolean(this.#deps.sandbox),
      extraDirs: this.#deps.extraDirs ?? [],
      env: stableEnvFingerprint(effectiveEnv),
    });

    const catalogStale =
      Boolean(params.mcpServers?.length) &&
      this.#mcpLoadedCatalogRevision !== undefined &&
      this.#mcpLoadedCatalogRevision !== params.catalogRevision;

    if (this.#client?.isAlive && this.#clientFingerprint === fingerprint && !catalogStale) {
      return this.#client;
    }

    await this.#disposeClient();

    const verified = this.#deps.checkBinary
      ? await this.#deps.checkBinary(this.#deps.binaryPath, params.signal)
      : await checkAgyBinary({ binaryPath: this.#deps.binaryPath, signal: params.signal });

    if (params.signal?.aborted) {
      throw makeAbortError();
    }

    const clientOptions: AgyAcpClientOptions = {
      binary: verified.binary,
      cwd: this.#deps.cwd,
      agentName: params.agentName,
      extraDirs: this.#deps.extraDirs,
      sandbox: this.#deps.sandbox,
      env: effectiveEnv,
    };

    const client = this.#deps.createClient
      ? this.#deps.createClient(clientOptions)
      : new AgyAcpClient(clientOptions);
    this.#client = client;
    this.#clientFingerprint = fingerprint;
    try {
      await client.initialize({ signal: params.signal, timeoutMs: params.timeoutMs });
      return client;
    } catch (err) {
      await this.#disposeClient(50);
      throw err;
    }
  }

  #clearStaleOpenedSession(staleSessionId: string): void {
    if (this.#openedOnClient === staleSessionId) {
      this.#openedOnClient = undefined;
      this.#configOptions = undefined;
    }
    if (this.#turns === 0 && this.#conversationId === staleSessionId) {
      this.#conversationId = undefined;
    }
  }

  async #openOrResumeSession(
    client: AgyAcpClientLike,
    params: {
      piSessionId: string;
      branchEntries: readonly SessionEntryLike[];
      allEntries?: readonly SessionEntryLike[];
      mcpServers: readonly AcpHttpMcpServer[];
      catalogRevision: number;
      signal?: AbortSignal;
      timeoutMs?: number;
    },
  ): Promise<{ sessionId: string; configOptions?: AgyAcpConfigOption[]; reusedExisting: boolean }> {
    const closeOpenedOnClient = async () => {
      const opened = this.#openedOnClient;
      this.#openedOnClient = undefined;
      this.#configOptions = undefined;
      if (opened && this.#client === client) {
        await client.closeSession?.(opened)?.catch(() => {});
      }
    };

    const tryResume = async (
      candidateId: string,
      markerTurns?: number,
    ): Promise<{ sessionId: string; configOptions?: AgyAcpConfigOption[] } | undefined> => {
      try {
        if (params.mcpServers.length > 0) this.#mcpLoadedCatalogRevision = params.catalogRevision;
        const resumed = await client.resumeSession({
          sessionId: candidateId,
          cwd: this.#deps.cwd,
          mcpServers: params.mcpServers,
          signal: params.signal,
          timeoutMs: params.timeoutMs,
        });
        const samePrevious = this.#conversationId === candidateId;
        this.#conversationId = resumed.sessionId;
        this.#piSessionId = params.piSessionId;
        this.#openedOnClient = resumed.sessionId;
        this.#configOptions = resumed.configOptions;
        this.#forkedFromKey = undefined;
        if (markerTurns !== undefined) {
          this.#turns = samePrevious ? Math.max(this.#turns, markerTurns) : markerTurns;
        }
        return { sessionId: resumed.sessionId, configOptions: resumed.configOptions };
      } catch (err) {
        if (isFatalSessionSetupError(err, params.signal, client)) {
          throw err;
        }
        return undefined;
      }
    };

    const tryFork = async (
      source: AgyForkSource,
      forkKey: string,
    ): Promise<{ sessionId: string; configOptions?: AgyAcpConfigOption[] } | undefined> => {
      if (!client.forkSession) return undefined;
      try {
        if (params.mcpServers.length > 0) this.#mcpLoadedCatalogRevision = params.catalogRevision;
        const forked = await client.forkSession({
          sessionId: source.conversationId,
          cwd: this.#deps.cwd,
          mcpServers: params.mcpServers,
          ...(source.messageId ? { messageId: source.messageId } : {}),
          signal: params.signal,
          timeoutMs: params.timeoutMs,
        });
        this.#conversationId = forked.sessionId;
        this.#piSessionId = params.piSessionId;
        this.#openedOnClient = forked.sessionId;
        this.#configOptions = forked.configOptions;
        this.#turns = source.turns;
        this.#forkedFromKey = forkKey;
        return { sessionId: forked.sessionId, configOptions: forked.configOptions };
      } catch (err) {
        if (isFatalSessionSetupError(err, params.signal, client)) {
          throw err;
        }
        return undefined;
      }
    };

    const createNewSession = async (): Promise<{
      sessionId: string;
      configOptions?: AgyAcpConfigOption[];
      reusedExisting: boolean;
    }> => {
      this.#conversationId = undefined;
      this.#turns = 0;
      this.#forkedFromKey = undefined;
      if (params.mcpServers.length > 0) this.#mcpLoadedCatalogRevision = params.catalogRevision;
      const created = await client.newSession({
        cwd: this.#deps.cwd,
        mcpServers: params.mcpServers,
        signal: params.signal,
        timeoutMs: params.timeoutMs,
      });
      this.#conversationId = created.sessionId;
      this.#piSessionId = params.piSessionId;
      this.#openedOnClient = created.sessionId;
      this.#configOptions = created.configOptions;
      return {
        sessionId: created.sessionId,
        configOptions: created.configOptions,
        reusedExisting: false,
      };
    };

    if (this.#piSessionId && this.#piSessionId !== params.piSessionId) {
      this.#inTurnContinuation = undefined;
      await closeOpenedOnClient();
      this.#conversationId = undefined;
      this.#turns = 0;
      this.#skipHistorySeed = false;
      this.#failedResumeIds.clear();
      this.#failedForkKeys.clear();
      this.#forkedFromKey = undefined;
    }

    const inTurn =
      this.#inTurnContinuation?.piSessionId === params.piSessionId
        ? this.#inTurnContinuation
        : undefined;
    if (inTurn) {
      const inTurnBranch = resolveInTurnBranchState(
        params.piSessionId,
        this.#deps.cwd,
        params.branchEntries,
        params.allEntries,
        inTurn.conversationId,
      );
      if (inTurnBranch === "ok") {
        this.#skipHistorySeed = false;
        const convId = inTurn.conversationId;
        if (
          this.#openedOnClient === convId &&
          this.#client === client &&
          this.#piSessionId === params.piSessionId
        ) {
          this.#turns = Math.max(1, this.#turns);
          return { sessionId: convId, configOptions: this.#configOptions, reusedExisting: true };
        }
        if (!this.#failedResumeIds.has(convId)) {
          if (this.#openedOnClient) {
            await closeOpenedOnClient();
          }
          const resumed = await tryResume(convId, Math.max(1, this.#turns));
          if (resumed) return { ...resumed, reusedExisting: false };
          this.#failedResumeIds.add(convId);
        }
        this.#inTurnContinuation = undefined;
        await closeOpenedOnClient();
        return createNewSession();
      }
      this.#inTurnContinuation = undefined;
    }

    const branchState = resolveAgyBranchState(
      params.piSessionId,
      this.#deps.cwd,
      params.branchEntries,
      params.allEntries,
    );

    switch (branchState.status) {
      case "active": {
        this.#skipHistorySeed = false;
        const markerId = branchState.state.conversationId;
        if (this.#failedResumeIds.has(markerId)) {
          if (this.#openedOnClient && this.#client === client) {
            return {
              sessionId: this.#openedOnClient,
              configOptions: this.#configOptions,
              reusedExisting: true,
            };
          }
          if (this.#openedOnClient) {
            await closeOpenedOnClient();
          }
          if (this.#conversationId && this.#conversationId !== markerId) {
            const resumed = await tryResume(this.#conversationId);
            if (resumed) return { ...resumed, reusedExisting: false };
            this.#conversationId = undefined;
            this.#turns = 0;
          }
          break;
        }

        if (this.#openedOnClient === markerId && this.#client === client) {
          this.#turns = Math.max(this.#turns, branchState.state.turns);
          return { sessionId: markerId, configOptions: this.#configOptions, reusedExisting: true };
        }
        if (this.#openedOnClient) {
          await closeOpenedOnClient();
        }
        const resumed = await tryResume(markerId, branchState.state.turns);
        if (resumed) return { ...resumed, reusedExisting: false };
        this.#failedResumeIds.add(markerId);
        this.#conversationId = undefined;
        this.#turns = 0;
        break;
      }

      case "fork": {
        this.#skipHistorySeed = false;
        const forkKey = `${branchState.source.conversationId}:${branchState.source.messageId ?? ""}`;
        if (
          this.#openedOnClient &&
          this.#client === client &&
          this.#piSessionId === params.piSessionId &&
          this.#forkedFromKey === forkKey
        ) {
          return {
            sessionId: this.#openedOnClient,
            configOptions: this.#configOptions,
            reusedExisting: true,
          };
        }
        if (!this.#failedForkKeys.has(forkKey)) {
          if (this.#openedOnClient) {
            await closeOpenedOnClient();
          }
          const forked = await tryFork(branchState.source, forkKey);
          if (forked) return { ...forked, reusedExisting: false };
          this.#failedForkKeys.add(forkKey);
        }
        if (
          this.#openedOnClient &&
          this.#client === client &&
          this.#piSessionId === params.piSessionId &&
          this.#turns === 0
        ) {
          return {
            sessionId: this.#openedOnClient,
            configOptions: this.#configOptions,
            reusedExisting: true,
          };
        }
        await closeOpenedOnClient();
        this.#conversationId = undefined;
        this.#turns = 0;
        this.#forkedFromKey = undefined;
        break;
      }

      case "invalidated":
      case "reset": {
        this.#skipHistorySeed = branchState.status === "reset";
        if (
          this.#openedOnClient &&
          this.#client === client &&
          this.#piSessionId === params.piSessionId &&
          this.#turns === 0
        ) {
          return {
            sessionId: this.#openedOnClient,
            configOptions: this.#configOptions,
            reusedExisting: true,
          };
        }
        await closeOpenedOnClient();
        this.#conversationId = undefined;
        this.#turns = 0;
        break;
      }

      case "none": {
        this.#skipHistorySeed = false;
        if (
          this.#openedOnClient &&
          this.#client === client &&
          this.#piSessionId === params.piSessionId
        ) {
          return {
            sessionId: this.#openedOnClient,
            configOptions: this.#configOptions,
            reusedExisting: true,
          };
        }
        if (this.#openedOnClient) {
          await closeOpenedOnClient();
          if (this.#turns === 0) {
            this.#conversationId = undefined;
          }
        }
        if (this.#conversationId && this.#piSessionId === params.piSessionId) {
          const resumed = await tryResume(this.#conversationId);
          if (resumed) return { ...resumed, reusedExisting: false };
          this.#conversationId = undefined;
          this.#turns = 0;
        }
        break;
      }
    }

    return createNewSession();
  }

  /**
   * Apply session config options in strict dependency order:
   * `mode -> model -> thought_level` (`model` can alter supported `thought_level` options).
   */
  async #syncSessionConfigTo(
    client: AgyAcpClientLike,
    sessionId: string,
    desired: { modelId: string; effort?: string; executionMode: AgyExecutionMode },
    initialOptions?: readonly AgyAcpConfigOption[],
    rpcOptions?: AcpRpcCallOptions,
  ): Promise<AgyAcpConfigOption[] | undefined> {
    let currentOptions = initialOptions;

    const modeOption = extractAcpConfigOption(currentOptions, "mode");
    const resolvedMode = resolveAcpExecutionMode(desired.executionMode, modeOption);
    if (modeOption && resolvedMode && modeOption.currentValue !== resolvedMode) {
      const updated = await client.setConfigOption(
        sessionId,
        modeOption.id,
        resolvedMode,
        rpcOptions,
      );
      if (updated.configOptions) currentOptions = updated.configOptions;
    }

    const modelOption = extractAcpConfigOption(currentOptions, "model");
    if (modelOption && modelOption.currentValue !== desired.modelId) {
      const updated = await client.setConfigOption(
        sessionId,
        modelOption.id,
        desired.modelId,
        rpcOptions,
      );
      if (updated.configOptions) currentOptions = updated.configOptions;
    }

    const thoughtOption = extractAcpConfigOption(currentOptions, "thought_level");
    const resolvedThought = resolveAcpThoughtLevel(desired.effort, thoughtOption);
    if (thoughtOption && resolvedThought && thoughtOption.currentValue !== resolvedThought) {
      const updated = await client.setConfigOption(
        sessionId,
        thoughtOption.id,
        resolvedThought,
        rpcOptions,
      );
      if (updated.configOptions) currentOptions = updated.configOptions;
    }

    return currentOptions ? [...currentOptions] : undefined;
  }

  async #syncSessionConfig(
    client: AgyAcpClientLike,
    sessionId: string,
    desired: { modelId: string; effort?: string; executionMode: AgyExecutionMode },
    initialOptions?: readonly AgyAcpConfigOption[],
    rpcOptions?: AcpRpcCallOptions,
  ): Promise<void> {
    this.#configOptions = await this.#syncSessionConfigTo(
      client,
      sessionId,
      desired,
      initialOptions,
      rpcOptions,
    );
  }

  async #prepareConfiguredSession(params: {
    modelId: string;
    effort?: string;
    executionMode: AgyExecutionMode;
    tools?: readonly BridgeToolDef[];
    sessionId: string;
    branchEntries: readonly SessionEntryLike[];
    allEntries?: readonly SessionEntryLike[];
    env?: Record<string, string>;
    signal?: AbortSignal;
    timeoutMs?: number;
  }): Promise<{
    client: AgyAcpClientLike;
    sessionId: string;
    bridgeServerName?: string;
  }> {
    const deadlineMs =
      typeof params.timeoutMs === "number" && params.timeoutMs > 0
        ? Date.now() + params.timeoutMs
        : undefined;
    const remainingMs = () =>
      deadlineMs !== undefined ? Math.max(1, deadlineMs - Date.now()) : undefined;

    const toolMode = this.#deps.getToolMode?.() ?? "pi";
    if (toolMode === "pi") {
      if (params.tools !== undefined) {
        this.#deps.bridge?.setTools(params.tools);
      } else {
        this.#deps.bridge?.refreshTools();
      }
    }
    const { agentName, bridgeServerName, mcpServers } = await this.#ensurePiToolsAgent(toolMode);
    const catalogRevision = mcpServers.length > 0 ? (this.#deps.bridge?.catalogRevision ?? 0) : 0;
    const client = await this.#ensureClient({
      agentName,
      mcpServers,
      catalogRevision,
      env: params.env,
      signal: params.signal,
      timeoutMs: remainingMs(),
    });
    const desiredConfig = {
      modelId: params.modelId,
      effort: params.effort,
      executionMode: params.executionMode,
    };
    try {
      const session = await this.#openOrResumeSession(client, {
        piSessionId: params.sessionId,
        branchEntries: params.branchEntries,
        allEntries: params.allEntries,
        mcpServers,
        catalogRevision,
        signal: params.signal,
        timeoutMs: remainingMs(),
      });
      let activeSessionId = session.sessionId;
      try {
        await this.#syncSessionConfig(
          client,
          activeSessionId,
          desiredConfig,
          session.configOptions,
          { signal: params.signal, timeoutMs: remainingMs() },
        );
      } catch (err) {
        if (!isAcpSessionNotFoundError(err)) {
          throw err;
        }
        this.#clearStaleOpenedSession(activeSessionId);
        if (!session.reusedExisting || params.signal?.aborted || !client.isAlive) {
          throw err;
        }
        const reopened = await this.#openOrResumeSession(client, {
          piSessionId: params.sessionId,
          branchEntries: params.branchEntries,
          allEntries: params.allEntries,
          mcpServers,
          catalogRevision,
          signal: params.signal,
          timeoutMs: remainingMs(),
        });
        await this.#syncSessionConfig(
          client,
          reopened.sessionId,
          desiredConfig,
          reopened.configOptions,
          { signal: params.signal, timeoutMs: remainingMs() },
        );
        activeSessionId = reopened.sessionId;
      }
      return { client, sessionId: activeSessionId, bridgeServerName };
    } catch (err) {
      if (isFatalSessionSetupError(err, params.signal, client)) {
        await this.#disposeClient(50);
      }
      throw err;
    }
  }

  async #awaitActiveWarmup(signal?: AbortSignal): Promise<void> {
    if (!this.#activeWarmup) return;
    const onWarmupAbort = () => this.#warmupAbort?.abort();
    signal?.addEventListener("abort", onWarmupAbort, { once: true });
    try {
      await this.#activeWarmup.catch(() => {});
    } finally {
      signal?.removeEventListener("abort", onWarmupAbort);
    }
    if (signal?.aborted) {
      throw makeAbortError("Antigravity turn aborted.");
    }
  }

  async #openTurnSession(
    params: StartTurnParams,
    effectiveTimeoutMs: number,
  ): Promise<{
    client: AgyAcpClientLike;
    sessionId: string;
    bridgeServerName?: string;
    remainingWatchdogMs: number;
  }> {
    const executionMode = params.executionMode ?? this.#deps.getExecutionMode?.() ?? "default";
    const setupStartedAt = Date.now();
    try {
      const configured = await this.#prepareConfiguredSession({
        modelId: params.modelId,
        effort: params.effort,
        executionMode,
        tools: params.tools,
        sessionId: params.sessionId,
        branchEntries: params.branchEntries,
        allEntries: params.allEntries,
        env: params.env,
        signal: params.signal,
        timeoutMs: effectiveTimeoutMs,
      });
      return {
        ...configured,
        remainingWatchdogMs: Math.max(
          1,
          effectiveTimeoutMs - Math.max(0, Date.now() - setupStartedAt),
        ),
      };
    } catch (err) {
      if (err instanceof AcpRequestStallError && this.#turns === 0) {
        this.#conversationId = undefined;
      }
      if (err instanceof Error && isAgyQuotaError(err.message)) {
        this.#lastQuotaError = err.message;
      }
      throw mapSessionSetupError(err, effectiveTimeoutMs, params.signal);
    }
  }

  async #openIsolatedSession(params: {
    agentName: string;
    modelId: string;
    effort?: string;
    mcpServers: readonly AcpHttpMcpServer[];
    env?: Record<string, string>;
    signal?: AbortSignal;
    effectiveTimeoutMs: number;
  }): Promise<{ client: AgyAcpClientLike; sessionId: string; remainingWatchdogMs: number }> {
    const deadlineMs =
      params.effectiveTimeoutMs > 0 ? Date.now() + params.effectiveTimeoutMs : undefined;
    const remainingMs = () =>
      deadlineMs !== undefined ? Math.max(1, deadlineMs - Date.now()) : undefined;

    const verified = this.#deps.checkBinary
      ? await this.#deps.checkBinary(this.#deps.binaryPath, params.signal)
      : await checkAgyBinary({ binaryPath: this.#deps.binaryPath, signal: params.signal });

    if (params.signal?.aborted) {
      throw makeAbortError("Antigravity turn aborted.");
    }

    const effectiveEnv = resolveAgyChildEnv({
      hostHindsightActive: this.#deps.isHostHindsightActive?.(),
      env: params.env,
    });
    const clientOptions: AgyAcpClientOptions = {
      binary: verified.binary,
      cwd: this.#deps.cwd,
      agentName: params.agentName,
      extraDirs: this.#deps.extraDirs,
      sandbox: this.#deps.sandbox,
      env: effectiveEnv,
    };
    const client = this.#deps.createClient
      ? this.#deps.createClient(clientOptions)
      : new AgyAcpClient(clientOptions);

    const setupStartedAt = Date.now();
    try {
      await client.initialize({ signal: params.signal, timeoutMs: remainingMs() });
      const created = await client.newSession({
        cwd: this.#deps.cwd,
        mcpServers: params.mcpServers,
        signal: params.signal,
        timeoutMs: remainingMs(),
      });
      await this.#syncSessionConfigTo(
        client,
        created.sessionId,
        { modelId: params.modelId, effort: params.effort, executionMode: "default" },
        created.configOptions,
        { signal: params.signal, timeoutMs: remainingMs() },
      );
      return {
        client,
        sessionId: created.sessionId,
        remainingWatchdogMs: Math.max(
          1,
          params.effectiveTimeoutMs - Math.max(0, Date.now() - setupStartedAt),
        ),
      };
    } catch (err) {
      await client.dispose(50).catch(() => {});
      throw mapSessionSetupError(err, params.effectiveTimeoutMs, params.signal);
    }
  }

  #createTurnGuard(externalSignal: AbortSignal | undefined, onAbort?: () => void): TurnGuard {
    const controller = new AgyTurnController();
    const acpTools = new Map<string, AgyToolView>();
    const quotaTracker = new AgyQuotaTurnTracker();
    const promptAbort = new AbortController();

    let sawFirstResponse = false;
    let timedOut = false;
    let timeoutTimer: ReturnType<typeof setTimeout> | undefined;

    const clearTimeoutTimer = () => {
      if (timeoutTimer) {
        clearTimeout(timeoutTimer);
        timeoutTimer = undefined;
      }
    };

    const noteFirstResponse = () => {
      if (sawFirstResponse) return;
      sawFirstResponse = true;
      clearTimeoutTimer();
    };

    const requestAbort = () => {
      clearTimeoutTimer();
      promptAbort.abort();
      onAbort?.();
    };

    const onExternalAbort = () => {
      requestAbort();
    };

    if (externalSignal) {
      if (externalSignal.aborted) {
        requestAbort();
      } else {
        externalSignal.addEventListener("abort", onExternalAbort, { once: true });
      }
    }

    return {
      controller,
      acpTools,
      quotaTracker,
      promptAbort,
      noteFirstResponse,
      isFirstResponseSeen: () => sawFirstResponse,
      isTimedOut: () => timedOut,
      armWatchdog: (remainingWatchdogMs, onTimeout) => {
        timeoutTimer = setTimeout(() => {
          if (sawFirstResponse || controller.isSettled || promptAbort.signal.aborted) return;
          timedOut = true;
          clearTimeoutTimer();
          onTimeout();
        }, remainingWatchdogMs);
        timeoutTimer.unref?.();
      },
      disarm: () => {
        externalSignal?.removeEventListener("abort", onExternalAbort);
        clearTimeoutTimer();
      },
      requestAbort,
    };
  }

  async #runWatchedPromptTurn(opts: {
    client: AgyAcpClientLike;
    sessionId: string;
    outboundPrompt: AcpContentBlock[];
    guard: TurnGuard;
    onThinkingDelta?: (activity: Extract<AgyActivity, { type: "thinking_delta" }>) => void;
    onBeforeTextDelta?: () => void;
    onTextDelta?: (activity: Extract<AgyActivity, { type: "text_delta" }>) => void;
    onToolActivity?: (activity: AgyToolActivity) => void;
    onBeforeExit?: () => void;
    onPartialProgress?: () => void;
    formatApiError?: (message: string, afterToolActivity: boolean) => Error;
    onQuotaError?: (message: string) => void;
    onCancelled?: () => void;
    onCompleted?: (lastMessageId?: string) => void;
    onUnhandledError?: (error: Error) => Error | void;
    onSettled?: () => void;
    onFinally?: () => Promise<void> | void;
  }): Promise<void> {
    const { client, sessionId, outboundPrompt, guard } = opts;
    const { controller, acpTools, quotaTracker, promptAbort, noteFirstResponse, isTimedOut } =
      guard;
    let lastMessageId: string | undefined;

    try {
      const promptResult = await client.prompt(sessionId, outboundPrompt, {
        signal: promptAbort.signal,
        onUpdate: (update) => {
          if (isTimedOut() || controller.isSettled) return;
          const activity = acpUpdateToActivity(update, acpTools);
          if (!activity) return;

          if (activity.type === "context_usage") {
            // Pre-turn `usage_update` (usedTokens === 0) must not disarm the watchdog or quota guard.
            if (activity.usedTokens > 0) {
              noteFirstResponse();
              quotaTracker.noteUsageUpdate();
            }
            controller.pushActivity(activity);
            return;
          }

          noteFirstResponse();

          if (activity.type === "thinking_delta") {
            if (activity.messageId) lastMessageId = activity.messageId;
            quotaTracker.noteThought();
            opts.onThinkingDelta?.(activity);
            controller.pushActivity(activity);
            return;
          }

          if (activity.type === "text_delta") {
            if (activity.messageId) lastMessageId = activity.messageId;
            opts.onBeforeTextDelta?.();
            quotaTracker.noteText(activity.text);
            opts.onTextDelta?.(activity);
            controller.pushActivity(activity);
            return;
          }

          opts.onToolActivity?.(activity);
        },
      });

      guard.disarm();
      if (isTimedOut() || controller.isSettled) return;
      opts.onBeforeExit?.();

      const normalizedUsage = normalizeAcpPromptUsage(promptResult.usage);
      const errorBanner = quotaTracker.detectTurnErrorBanner({
        totalTokens: normalizedUsage?.totalTokens,
        outputTokens: normalizedUsage?.outputTokens,
      });
      if (errorBanner?.kind === "quota") {
        if (quotaTracker.hasToolActivity) {
          opts.onPartialProgress?.();
        }
        opts.onQuotaError?.(errorBanner.message);
        controller.fail(new AgyQuotaError(errorBanner.message, { resetsIn: errorBanner.resetsIn }));
        opts.onSettled?.();
        return;
      }
      if (errorBanner?.kind === "api_error") {
        const afterToolActivity = quotaTracker.hasToolActivity;
        if (afterToolActivity) {
          opts.onPartialProgress?.();
        }
        const error =
          opts.formatApiError?.(errorBanner.message, afterToolActivity) ??
          new Error(classifyAgyApiError(errorBanner.message).message);
        controller.fail(error);
        opts.onSettled?.();
        return;
      }

      if (promptResult.stopReason === "cancelled") {
        opts.onCancelled?.();
        controller.finish({ status: "aborted", stopReason: "aborted" });
        opts.onSettled?.();
        return;
      }

      const stopError = classifyAcpStopReasonFailure(promptResult.stopReason);
      if (stopError) {
        controller.fail(new Error(stopError));
        opts.onSettled?.();
        return;
      }

      opts.onCompleted?.(lastMessageId);
      controller.finish({
        status: "completed",
        stopReason: promptResult.stopReason,
        usage: normalizedUsage,
      });
      opts.onSettled?.();
    } catch (err) {
      guard.disarm();
      if (isTimedOut() || controller.isSettled) return;
      opts.onBeforeExit?.();

      if (promptAbort.signal.aborted || isAbortError(err)) {
        opts.onCancelled?.();
        controller.finish({ status: "aborted", stopReason: "aborted" });
        opts.onSettled?.();
        return;
      }

      if (quotaTracker.hasToolActivity) {
        opts.onPartialProgress?.();
      }
      const error = err instanceof Error ? err : new Error(String(err));
      if (isAgyQuotaError(error.message)) {
        opts.onQuotaError?.(error.message);
        controller.fail(new AgyQuotaError(error.message));
        opts.onSettled?.();
        return;
      }

      const finalError = opts.onUnhandledError?.(error) ?? error;
      controller.fail(finalError);
      opts.onSettled?.();
    } finally {
      await opts.onFinally?.();
    }
  }

  async #interruptActiveTurn(
    active: ActiveTurn,
    options?: {
      messages?: TranscriptContext["messages"];
      samePiSession?: boolean;
      allowImages?: boolean;
      outMediaBatches?: BridgedToolMediaBatch[];
      stagedMedia?: Map<string, BridgedToolMediaItem[]>;
      signal?: AbortSignal;
    },
  ): Promise<void> {
    if (this.#activeTurn === active) {
      this.#activeTurn = undefined;
    }

    const bridge = this.#deps.bridge;
    const resolvedCount =
      options?.samePiSession && options.messages
        ? this.#resolveBridgeResultsFor(bridge, options.messages, {
            allowImages: options.allowImages,
            labels: active.bridgeCallLabels,
            outMediaBatches: options.outMediaBatches,
            stagedMedia: options.stagedMedia,
          })
        : 0;
    const cancelledCount =
      bridge?.cancelPendingCalls("antigravity: turn interrupted before tool call ran.") ?? 0;
    this.#stagedToolMedia.clear();

    if ((resolvedCount > 0 || cancelledCount > 0) && bridge) {
      await bridge.flushResponses();
    }

    if (resolvedCount > 0 && !active.controller.isSettled) {
      const ackTimeoutMs =
        this.#deps.bridgedToolAckTimeoutMs ?? DEFAULT_BRIDGED_TOOL_ACK_TIMEOUT_MS;
      await active.waitForBridgedToolsAck(ackTimeoutMs, options?.signal);
    }

    if (!active.controller.isSettled) {
      active.requestAbort();
    }

    if (active.controller.isSettled && !active.client.isAlive) {
      return;
    }

    const graceMs = this.#deps.cancelGraceMs ?? DEFAULT_CANCEL_GRACE_MS;
    let graceTimer: ReturnType<typeof setTimeout> | undefined;
    let onAbort: (() => void) | undefined;
    let timedOutOrAborted = false;

    const racePromises: Array<Promise<"done" | "stop">> = [active.done.then(() => "done" as const)];
    if (graceMs > 0) {
      racePromises.push(
        new Promise<"stop">((resolve) => {
          graceTimer = setTimeout(() => {
            timedOutOrAborted = true;
            resolve("stop");
          }, graceMs);
          graceTimer.unref?.();
        }),
      );
    }
    if (options?.signal) {
      if (options.signal.aborted) {
        timedOutOrAborted = true;
      } else {
        racePromises.push(
          new Promise<"stop">((resolve) => {
            onAbort = () => {
              timedOutOrAborted = true;
              resolve("stop");
            };
            options.signal?.addEventListener("abort", onAbort, { once: true });
          }),
        );
      }
    }

    try {
      const outcome = timedOutOrAborted ? "stop" : await Promise.race(racePromises);
      if (outcome === "stop" || timedOutOrAborted) {
        await this.#disposeClient(50);
      }
    } finally {
      if (graceTimer) clearTimeout(graceTimer);
      if (onAbort) options?.signal?.removeEventListener("abort", onAbort);
    }
  }

  /**
   * Settle any active turn and pending bridge calls when Pi's agent loop finishes
   * (`agent_end`), e.g. when a tool batch terminates early or aborts mid-turn.
   */
  async settleAfterAgentEnd(): Promise<void> {
    this.#stagedToolMedia.clear();
    this.#inTurnContinuation = undefined;
    const active = this.#activeTurn;
    if (!active) {
      const cancelled = this.#deps.bridge?.cancelPendingCalls() ?? 0;
      if (cancelled > 0) {
        await this.#deps.bridge?.flushResponses();
      }
      return;
    }
    if (active.controller.isSettled) {
      this.#activeTurn = undefined;
      const cancelled = this.#deps.bridge?.cancelPendingCalls() ?? 0;
      if (cancelled > 0) {
        await this.#deps.bridge?.flushResponses();
      }
      return;
    }
    await this.#interruptActiveTurn(active);
  }

  async startOrContinueTurn(params: StartTurnParams): Promise<TurnSessionHandle> {
    const active = this.#activeTurn;
    const allowImages = params.allowImages ?? true;
    let continuationMediaBatches: BridgedToolMediaBatch[] = [];

    // 1. Continuation wave: attach to an active or settled-but-unconsumed turn ONLY when trailing messages are tool results.
    if (active) {
      const samePiSession = active.piSessionId === params.sessionId;
      const canContinue =
        samePiSession &&
        !active.controller.isConsumed &&
        isContinuationAfterToolUse(params.messages);
      if (canContinue) {
        const activeToolsBeforeAck = active.getActiveAcpToolIds();
        this.#resolveBridgeResultsFor(this.#deps.bridge, params.messages, {
          allowImages,
          labels: active.bridgeCallLabels,
          outMediaBatches: active.pendingToolMediaBatches,
          stagedMedia: this.#stagedToolMedia,
        });
        if (active.pendingToolMediaBatches.length === 0 || active.controller.isSettled) {
          return {
            controller: active.controller,
            signalTurnAbort: () => active.requestAbort(),
          };
        }

        const bridge = this.#deps.bridge;
        if ((bridge?.pendingCount ?? 0) > 0) {
          return {
            controller: active.controller,
            signalTurnAbort: () => active.requestAbort(),
          };
        }

        await bridge?.flushResponses();
        let acked = true;
        if (!active.controller.isSettled) {
          const ackTimeoutMs =
            this.#deps.bridgedToolAckTimeoutMs ?? DEFAULT_BRIDGED_TOOL_ACK_TIMEOUT_MS;
          acked = await active.waitForBridgedToolsAck(ackTimeoutMs, params.signal);
        }

        if (
          !active.controller.isSettled &&
          (bridge?.pendingCount ?? 0) === 0 &&
          !active.hasActiveAcpTools()
        ) {
          const settleMs = this.#deps.siblingToolSettleMs ?? DEFAULT_SIBLING_TOOL_SETTLE_MS;
          await active.waitForSiblingToolSettle(settleMs, params.signal);
        }

        const activeToolsAfterSettle = active.getActiveAcpToolIds();
        const hasNewSiblingTool = [...activeToolsAfterSettle].some(
          (id) => !activeToolsBeforeAck.has(id),
        );
        const hasRemainingSiblingTool = acked && activeToolsAfterSettle.size > 0;
        if (
          !active.controller.isSettled &&
          ((bridge?.pendingCount ?? 0) > 0 || hasNewSiblingTool || hasRemainingSiblingTool)
        ) {
          return {
            controller: active.controller,
            signalTurnAbort: () => active.requestAbort(),
          };
        }

        continuationMediaBatches = active.pendingToolMediaBatches.splice(0);
        const continueConversationId =
          this.#turns > 0 || active.isFirstResponseSeen?.() ? active.sessionId : undefined;
        await this.#interruptActiveTurn(active, {
          samePiSession: true,
          signal: params.signal,
        });
        this.#inTurnContinuation = continueConversationId
          ? { piSessionId: params.sessionId, conversationId: continueConversationId }
          : undefined;
      } else {
        const steeredBatches = samePiSession ? [...active.pendingToolMediaBatches] : [];
        active.pendingToolMediaBatches.length = 0;
        const continueConversationId =
          samePiSession && (this.#turns > 0 || active.isFirstResponseSeen?.())
            ? active.sessionId
            : undefined;
        await this.#interruptActiveTurn(active, {
          messages: params.messages,
          samePiSession,
          allowImages,
          outMediaBatches: steeredBatches,
          stagedMedia: this.#stagedToolMedia,
          signal: params.signal,
        });
        this.#inTurnContinuation = continueConversationId
          ? { piSessionId: params.sessionId, conversationId: continueConversationId }
          : undefined;
        if (samePiSession && steeredBatches.length > 0) {
          continuationMediaBatches = steeredBatches;
        }
      }
    }

    if (params.signal?.aborted) {
      throw makeAbortError("Antigravity turn aborted.");
    }

    await this.#awaitActiveWarmup(params.signal);

    const effectiveParams: StartTurnParams =
      params.getBranchEntries || params.getAllEntries
        ? {
            ...params,
            branchEntries: params.getBranchEntries?.() ?? params.branchEntries,
            allEntries: params.getAllEntries?.() ?? params.allEntries,
          }
        : params;

    const effectiveTimeoutMs = computeEffectiveTimeoutMs(
      effectiveParams.timeoutMs,
      this.#deps.firstResponseTimeoutMs,
    );

    // 2. Fresh ACP prompt turn.
    const { client, sessionId, bridgeServerName, remainingWatchdogMs } =
      await this.#openTurnSession(effectiveParams, effectiveTimeoutMs);

    const guard = this.#createTurnGuard(params.signal);
    const { controller, acpTools, quotaTracker, noteFirstResponse, isFirstResponseSeen } = guard;
    const workingTracker = new AgyWorkingStatusTracker();
    let lastWorkingStatus: string | undefined;

    const setWorkingStatus = (next: string | undefined) => {
      if (next === lastWorkingStatus) return;
      lastWorkingStatus = next;
      this.#deps.onWorkingStatus?.(next);
    };

    const ackWaiters = new Set<() => void>();
    const siblingWaiters = new Set<() => void>();
    const notifyAckWaiters = () => {
      for (const wake of ackWaiters) {
        wake();
      }
    };
    const notifySiblingWaiters = () => {
      for (const wake of siblingWaiters) {
        wake();
      }
    };
    const isActiveTool = (tool: AgyToolView) =>
      (tool.status === "in_progress" || tool.status === "pending") && !tool.finishedEmitted;
    const isInProgressBridgedTool = (tool: AgyToolView) =>
      tool.status === "in_progress" &&
      !tool.finishedEmitted &&
      isBridgedMcpTool(tool, bridgeServerName);
    const getActiveAcpToolIds = (): Set<string> => {
      const ids = new Set<string>();
      for (const [id, tool] of acpTools.entries()) {
        if (isActiveTool(tool)) {
          ids.add(id);
        }
      }
      return ids;
    };
    const hasActiveAcpTools = (): boolean => {
      for (const tool of acpTools.values()) {
        if (isActiveTool(tool)) {
          return true;
        }
      }
      return false;
    };
    const hasInProgressBridgedTools = (): boolean => {
      for (const tool of acpTools.values()) {
        if (isInProgressBridgedTool(tool)) {
          return true;
        }
      }
      return false;
    };
    const waitForBridgedToolsAck = (timeoutMs: number, signal?: AbortSignal): Promise<boolean> => {
      if (controller.isSettled) {
        return Promise.resolve(false);
      }
      if (!hasInProgressBridgedTools()) {
        return Promise.resolve(true);
      }
      if (signal?.aborted || timeoutMs <= 0) {
        return Promise.resolve(false);
      }
      return new Promise<boolean>((resolve) => {
        let timer: ReturnType<typeof setTimeout> | undefined;
        const finish = (acked: boolean) => {
          ackWaiters.delete(onUpdate);
          if (timer) clearTimeout(timer);
          signal?.removeEventListener("abort", onAbort);
          resolve(acked);
        };
        const onAbort = () => finish(false);
        const onUpdate = () => {
          if (controller.isSettled || signal?.aborted) {
            finish(false);
            return;
          }
          if (!hasInProgressBridgedTools()) {
            finish(true);
          }
        };
        ackWaiters.add(onUpdate);
        timer = setTimeout(() => finish(false), timeoutMs);
        timer.unref?.();
        signal?.addEventListener("abort", onAbort, { once: true });
      });
    };
    const waitForSiblingToolSettle = (settleMs: number, signal?: AbortSignal): Promise<void> => {
      if (
        controller.isSettled ||
        hasActiveAcpTools() ||
        (this.#deps.bridge?.pendingCount ?? 0) > 0 ||
        signal?.aborted ||
        settleMs <= 0
      ) {
        return Promise.resolve();
      }
      return new Promise<void>((resolve) => {
        let timer: ReturnType<typeof setTimeout> | undefined;
        const finish = () => {
          siblingWaiters.delete(onSignal);
          if (timer) clearTimeout(timer);
          signal?.removeEventListener("abort", finish);
          resolve();
        };
        const onSignal = () => {
          finish();
        };
        siblingWaiters.add(onSignal);
        timer = setTimeout(finish, settleMs);
        timer.unref?.();
        signal?.addEventListener("abort", finish, { once: true });
      });
    };

    const activeTurn: ActiveTurn = {
      controller,
      client,
      sessionId,
      piSessionId: params.sessionId,
      bridgeCallLabels: new Map(),
      pendingToolMediaBatches: [],
      noteFirstResponse,
      isFirstResponseSeen,
      noteBridgeCall: () => {
        quotaTracker.noteToolActivity();
        notifySiblingWaiters();
      },
      requestAbort: guard.requestAbort,
      done: Promise.resolve(),
      getActiveAcpToolIds,
      hasActiveAcpTools,
      waitForBridgedToolsAck,
      waitForSiblingToolSettle,
    };
    this.#activeTurn = activeTurn;
    if (this.#inTurnContinuation?.piSessionId === params.sessionId) {
      this.#inTurnContinuation = {
        piSessionId: params.sessionId,
        conversationId: sessionId,
        owner: activeTurn,
      };
    }

    const cleanupActive = (dropTurn = false) => {
      guard.disarm();
      setWorkingStatus(undefined);
      if (this.#activeTurn === activeTurn && (dropTurn || controller.isConsumed)) {
        this.#activeTurn = undefined;
      }
    };

    const dropIfConsumed = () => {
      if (this.#activeTurn === activeTurn && controller.isConsumed) {
        this.#activeTurn = undefined;
      }
    };

    guard.armWatchdog(remainingWatchdogMs, () => {
      cleanupActive(true);
      try {
        client.cancelSession(sessionId);
      } catch {
        // Best-effort cancel before hard client disposal.
      }
      if (this.#turns === 0) {
        this.#conversationId = undefined;
      }
      void this.#disposeClient(50);
      controller.fail(new AgyFirstResponseTimeoutError(effectiveTimeoutMs));
    });

    let turnRecorded = false;
    const recordTurnState = (requireFirstResponse: boolean, lastMessageId?: string) => {
      if (turnRecorded) return;
      if (requireFirstResponse && !isFirstResponseSeen()) return;
      turnRecorded = true;
      this.#turns += 1;
      this.#deps.onPersistedState?.({
        version: 1,
        kind: "conversation",
        sessionId: params.sessionId,
        conversationId: sessionId,
        cwd: this.#deps.cwd,
        turns: this.#turns,
        ...(lastMessageId ? { lastMessageId } : {}),
      });
    };

    const clearOwnedInTurnContinuation = () => {
      if (this.#inTurnContinuation?.owner === activeTurn) {
        this.#inTurnContinuation = undefined;
      }
    };

    const flushBackgroundNativeTools = () => {
      for (const [callId, tool] of acpTools.entries()) {
        if (
          tool.status !== "in_progress" ||
          tool.finishedEmitted ||
          tool.deferredEmitted ||
          isBridgedMcpTool(tool, bridgeServerName)
        ) {
          continue;
        }
        tool.deferredEmitted = true;
        const doneActivity: AgyActivity = {
          type: "tool_done",
          callId,
          title: tool.title,
          ...(tool.name ? { name: tool.name } : {}),
          ...(tool.kind ? { kind: tool.kind } : {}),
          ...(tool.locations ? { locations: tool.locations } : {}),
          ...(tool.rawInput ? { rawInput: tool.rawInput } : {}),
          output: tool.output ?? BACKGROUND_ACP_TOOL_MESSAGE,
        };
        setWorkingStatus(workingTracker.onActivity(doneActivity));
        controller.pushActivity(doneActivity);
      }
    };

    const shouldSeedHistory = this.#turns === 0 && !this.#skipHistorySeed && !params.promptReplaced;
    this.#skipHistorySeed = false;

    const toolMode = this.toolMode;
    const customSys =
      this.#turns === 0
        ? params.systemPromptAppend?.trim()
        : extractTrailingSystemPromptUpdate(params.messages, {
            omitPiToolSections: toolMode !== "pi",
          });
    const hasToolContinuationFallback =
      continuationMediaBatches.length === 0 &&
      params.prompt.length === 0 &&
      !params.promptReplaced &&
      isContinuationAfterToolUse(params.messages);
    const livePrompt: AcpContentBlock[] =
      continuationMediaBatches.length > 0
        ? buildToolMediaContinuationPrompt(continuationMediaBatches, params.prompt)
        : hasToolContinuationFallback
          ? [{ type: "text", text: RETRY_AFTER_TOOL_CONTINUATION_PROMPT }]
          : params.prompt;

    const hasSynthesizedTrailingPrompt =
      continuationMediaBatches.length > 0 || hasToolContinuationFallback;
    let outboundPrompt: AcpContentBlock[];
    if (shouldSeedHistory) {
      const seeded = buildSeededSessionPrompt(params.messages, {
        allowImages,
        customSystemContext: customSys,
        ...(hasSynthesizedTrailingPrompt ? { trailingPrompt: livePrompt } : {}),
      });
      outboundPrompt = seeded.length > 0 ? seeded : prependSystemContext(livePrompt, customSys);
    } else {
      outboundPrompt = prependSystemContext(livePrompt, customSys);
    }

    // Fire `session/prompt` asynchronously while `streamSimple` consumes `controller.drainWave()`.
    activeTurn.done = this.#runWatchedPromptTurn({
      client,
      sessionId,
      outboundPrompt,
      guard,
      onThinkingDelta: (activity) => {
        setWorkingStatus(workingTracker.onActivity(activity));
        notifySiblingWaiters();
      },
      onBeforeTextDelta: flushBackgroundNativeTools,
      onTextDelta: (activity) => {
        setWorkingStatus(workingTracker.onActivity(activity));
        notifySiblingWaiters();
      },
      onToolActivity: (activity) => {
        quotaTracker.noteToolActivity();
        if (!isBridgedMcpTool(activity, bridgeServerName)) {
          setWorkingStatus(workingTracker.onActivity(activity));
          controller.pushActivity(activity);
        }
        notifyAckWaiters();
        if (hasActiveAcpTools()) {
          notifySiblingWaiters();
        }
      },
      onBeforeExit: () => {
        clearOwnedInTurnContinuation();
        cleanupActive(false);
      },
      onPartialProgress: () => {
        recordTurnState(true);
      },
      formatApiError: (message, afterToolActivity) => {
        if (isStaleAgyModelCatalogError(message)) {
          if (this.#turns === 0) this.#conversationId = undefined;
          if (this.#activeTurn === activeTurn) this.#activeTurn = undefined;
          if (this.#client === client) {
            void this.#disposeClient(50);
          }
          return new Error(`Upstream provider returned an error: ${message}`);
        }
        if ((this.#turns > 0 || afterToolActivity) && isTransientAgyNotFoundError(message)) {
          return new Error(`Upstream provider returned an error: ${message}`);
        }
        return new Error(classifyAgyApiError(message).message);
      },
      onQuotaError: (message) => {
        this.#lastQuotaError = message;
      },
      onCancelled: () => {
        recordTurnState(true);
      },
      onCompleted: (lastMessageId) => {
        // Materialize background native tool steps before settling so Pi renders their non-error state.
        flushBackgroundNativeTools();
        this.#lastQuotaError = undefined;
        recordTurnState(false, lastMessageId);
      },
      onUnhandledError: (error) => {
        if (isAcpSessionNotFoundError(error) && !isFirstResponseSeen()) {
          this.#clearStaleOpenedSession(sessionId);
          if (!client.isAlive) {
            void this.#disposeClient(50);
          }
          return new Error(`Upstream provider returned an error: ${error.message}`);
        }
        if (isAcpInvalidParamsError(error) && client.isAlive) {
          return undefined;
        }
        if (!isFirstResponseSeen() || !client.isAlive) {
          if (this.#turns === 0) this.#conversationId = undefined;
          void this.#disposeClient(50);
        }
        return undefined;
      },
      onSettled: dropIfConsumed,
      onFinally: () => {
        notifyAckWaiters();
        notifySiblingWaiters();
      },
    });

    return {
      controller,
      signalTurnAbort: guard.requestAbort,
    };
  }

  /**
   * Run a stateless, toolless one-off request (e.g. `/compact` summarization,
   * `/btw` side threads, cache warming) on an isolated ACP worker process so it
   * never mutates or pollutes the main conversation's context or state.
   */
  async startEphemeralTurn(params: StartEphemeralTurnParams): Promise<TurnSessionHandle> {
    if (params.signal?.aborted) {
      throw makeAbortError("Antigravity turn aborted.");
    }

    const effectiveTimeoutMs = computeEffectiveTimeoutMs(
      params.timeoutMs,
      this.#deps.firstResponseTimeoutMs,
    );

    this.#ephemeralAgentHandle ??= createToollessAgent({ agentsDir: this.#deps.agentsDir });
    await this.#ephemeralAgentHandle.write();

    const { client, sessionId, remainingWatchdogMs } = await this.#openIsolatedSession({
      agentName: this.#ephemeralAgentHandle.agentName,
      modelId: params.modelId,
      effort: params.effort,
      mcpServers: [],
      env: params.env,
      signal: params.signal,
      effectiveTimeoutMs,
    });

    const guard = this.#createTurnGuard(params.signal);
    guard.armWatchdog(remainingWatchdogMs, () => {
      try {
        client.cancelSession(sessionId);
      } catch {
        // Best-effort cancel before hard client disposal.
      }
      void client.dispose(50).catch(() => {});
      guard.controller.fail(new AgyFirstResponseTimeoutError(effectiveTimeoutMs));
    });

    const outboundPrompt = prependSystemContext(params.prompt, params.systemPromptAppend);

    void this.#runWatchedPromptTurn({
      client,
      sessionId,
      outboundPrompt,
      guard,
      onFinally: async () => {
        await client.closeSession?.(sessionId).catch(() => {});
        await client.dispose(2_500).catch(() => {});
      },
    });

    return {
      controller: guard.controller,
      signalTurnAbort: guard.requestAbort,
    };
  }

  /** True when `messages` ends with `toolResult`s matching an active auxiliary turn's bridge calls. */
  matchesAuxiliaryTurn(messages: TranscriptContext["messages"]): boolean {
    return this.#findMatchingAuxiliaryTurn(messages) !== undefined;
  }

  #findMatchingAuxiliaryTurn(messages: TranscriptContext["messages"]): AuxiliaryTurn | undefined {
    for (const aux of this.#auxTurns) {
      if (aux.bridge.pendingCount === 0) continue;
      const pendingIds = new Set(aux.bridge.pendingCallIds);
      if (collectTurnToolResults(messages, pendingIds).length > 0) {
        return aux;
      }
    }
    return undefined;
  }

  /**
   * Run or continue an isolated, tool-bridged one-off turn (e.g. Watchdog
   * boundary reviews, permission arbiter, or foreground subagents) on its own
   * ACP worker and loopback MCP bridge, never touching main session state.
   */
  async startOrContinueAuxiliaryTurn(params: StartAuxiliaryTurnParams): Promise<TurnSessionHandle> {
    const existing = this.#findMatchingAuxiliaryTurn(params.messages);
    if (existing) {
      this.#resolveBridgeResultsFor(existing.bridge, params.messages, { allowImages: false });
      return {
        controller: existing.controller,
        signalTurnAbort: () => existing.requestAbort(),
        onConsumed: () => {
          if (existing.promptDone) {
            this.#auxTurns.delete(existing);
          }
        },
      };
    }

    if (params.signal?.aborted) {
      throw makeAbortError("Antigravity turn aborted.");
    }

    const effectiveTimeoutMs = computeEffectiveTimeoutMs(
      params.timeoutMs,
      this.#deps.firstResponseTimeoutMs,
    );

    const auxId = randomUUID().replaceAll("-", "").slice(0, 12);
    const auxServerName = `pi-aux-${auxId}`;
    const auxToken = randomUUID();
    const auxBridge = new AgyPiBridge(auxServerName, undefined, auxServerName);
    auxBridge.requireToken(auxToken);
    const toolSnapshot = params.tools.map((tool) => ({ ...tool }));
    auxBridge.setTools(toolSnapshot);

    const auxAgent = createAuxiliaryToolsAgent(
      { serverName: auxServerName },
      { agentsDir: this.#deps.agentsDir },
    );

    let activeClient: AgyAcpClientLike;
    let sessionId: string;
    let remainingWatchdogMs: number;
    try {
      await auxBridge.start();
      await auxAgent.write();
      if (!auxBridge.url) {
        throw new Error("antigravity: auxiliary MCP bridge failed to expose a URL.");
      }

      const opened = await this.#openIsolatedSession({
        agentName: auxAgent.agentName,
        modelId: params.modelId,
        effort: params.effort,
        mcpServers: [buildBridgeMcpServer(auxServerName, auxBridge.url, auxToken)],
        env: params.env,
        signal: params.signal,
        effectiveTimeoutMs,
      });
      activeClient = opened.client;
      sessionId = opened.sessionId;
      remainingWatchdogMs = opened.remainingWatchdogMs;
    } catch (err) {
      await auxBridge.close().catch(() => {});
      await auxAgent.remove().catch(() => {});
      throw err;
    }

    let cleanupPromise: Promise<void> | undefined;
    const guard = this.#createTurnGuard(params.signal, () => {
      const cancelled = auxBridge.cancelPendingCalls(
        "antigravity: auxiliary turn aborted while tool call was pending.",
      );
      if (cancelled > 0) {
        void auxBridge.flushResponses().catch(() => {});
      }
    });
    const { controller, quotaTracker, promptAbort, noteFirstResponse, isTimedOut } = guard;

    const cleanup = (disposeGraceMs = 2_500): Promise<void> => {
      cleanupPromise ??= (async () => {
        guard.disarm();
        const cancelled = auxBridge.cancelPendingCalls(
          "antigravity: auxiliary turn ended while tool call was pending.",
        );
        if (cancelled > 0) {
          await auxBridge.flushResponses().catch(() => {});
        }
        await activeClient.closeSession?.(sessionId).catch(() => {});
        await activeClient.dispose(disposeGraceMs).catch(() => {});
        await auxBridge.close().catch(() => {});
        await auxAgent.remove().catch(() => {});
      })();
      return cleanupPromise;
    };

    const auxTurn: AuxiliaryTurn = {
      controller,
      bridge: auxBridge,
      requestAbort: guard.requestAbort,
      cleanup,
      promptDone: false,
    };
    this.#auxTurns.add(auxTurn);

    auxBridge.setOnCall((call) => {
      if (isTimedOut() || controller.isSettled || promptAbort.signal.aborted) return false;
      noteFirstResponse();
      quotaTracker.noteToolActivity();
      controller.pushActivity({
        type: "bridge_call",
        callId: call.id,
        name: call.tool,
        args: call.args,
      });
      return true;
    });

    guard.armWatchdog(remainingWatchdogMs, () => {
      try {
        activeClient.cancelSession(sessionId);
      } catch {
        // Best-effort cancel before hard client disposal.
      }
      void cleanup(50);
      this.#auxTurns.delete(auxTurn);
      controller.fail(new AgyFirstResponseTimeoutError(effectiveTimeoutMs));
    });

    const outboundPrompt = prependSystemContext(params.prompt, params.systemPromptAppend);

    void this.#runWatchedPromptTurn({
      client: activeClient,
      sessionId,
      outboundPrompt,
      guard,
      onToolActivity: (activity) => {
        if (isBridgedMcpTool(activity, auxServerName)) {
          quotaTracker.noteToolActivity();
        }
      },
      onFinally: async () => {
        auxTurn.promptDone = true;
        await cleanup(2_500);
        if (controller.isConsumed || promptAbort.signal.aborted) {
          this.#auxTurns.delete(auxTurn);
        }
      },
    });

    return {
      controller,
      signalTurnAbort: guard.requestAbort,
      onConsumed: () => {
        if (auxTurn.promptDone) {
          this.#auxTurns.delete(auxTurn);
        }
      },
    };
  }

  #resolveBridgeResultsFor(
    bridge: AgyPiBridge | undefined,
    messages: Parameters<typeof collectTurnToolResults>[0],
    options?: {
      allowImages?: boolean;
      labels?: ReadonlyMap<string, string>;
      outMediaBatches?: BridgedToolMediaBatch[];
      stagedMedia?: Map<string, BridgedToolMediaItem[]>;
    },
  ): number {
    if (!bridge || bridge.pendingCount === 0) return 0;
    const pendingIds = new Set(bridge.pendingCallIds);
    const results = collectTurnToolResults(messages, pendingIds);
    let resolved = 0;
    for (const item of results) {
      const staged = options?.stagedMedia?.get(item.callId);
      if (staged) options?.stagedMedia?.delete(item.callId);
      const { mcpContent, mediaBatch } = splitToolResultMedia(item, {
        allowMedia: options?.allowImages ?? true,
        label: options?.labels?.get(item.callId),
        stagedMedia: staged,
      });
      if (
        bridge.resolveCall(item.callId, {
          content: mcpContent,
          isError: item.isError,
        })
      ) {
        resolved += 1;
        if (mediaBatch) {
          options?.outMediaBatches?.push(mediaBatch);
        }
      }
    }
    return resolved;
  }
}
