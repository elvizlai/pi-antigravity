import type { JsonObject, TranscriptContext } from "@earendil-works/pi-ai";
import {
  type AcpContentBlock,
  type AcpHttpMcpServer,
  type AcpInitializeResult,
  AcpRequestStallError,
  type AcpRpcCallOptions,
  type AcpSessionResult,
  type AgyAcpClientOptions,
  isAcpInvalidParamsError,
} from "../acp/client.ts";
import {
  type AgyAcpConfigOption,
  type AgyExecutionMode,
  extractAcpConfigOption,
  resolveAcpExecutionMode,
  resolveAcpThoughtLevel,
} from "../acp/models.ts";
import { type AgyQuotaNotice, isAgyQuotaError } from "../acp/quota.ts";
import { isAbortError, makeAbortError } from "../acp/shared.ts";
import type { AgyPiBridge, BridgeToolDef } from "../bridge/server.ts";
import {
  type BridgedToolMediaBatch,
  type BridgedToolMediaItem,
  collectTurnToolResults,
  sanitizeSurrogates,
  splitToolResultMedia,
} from "./prompt.ts";
import type { AgyToolMode } from "./settings.ts";
import type { AgyConversationState, AgyForkSource, SessionEntryLike } from "./state.ts";
import type { AgyTurnController } from "./turn.ts";

export const DEFAULT_FIRST_RESPONSE_TIMEOUT_MS = 120_000;
export const DEFAULT_ISOLATED_IDLE_TTL_MS = 90_000;
export const MAX_ISOLATED_AUX_SERVERS = 16;
export const MAX_MAIN_MCP_ROTATIONS = 16;
export const DEFAULT_CANCEL_GRACE_MS = 5_000;
export const DEFAULT_BRIDGED_TOOL_ACK_TIMEOUT_MS = 500;
export const DEFAULT_SIBLING_TOOL_SETTLE_MS = 50;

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
  listSessions?(options?: AcpRpcCallOptions): Promise<unknown>;
  newSession(options: {
    cwd: string;
    mcpServers?: readonly AcpHttpMcpServer[];
    systemPromptAppend?: string;
    signal?: AbortSignal;
    timeoutMs?: number;
  }): Promise<AcpSessionResult>;
  resumeSession(options: {
    sessionId: string;
    cwd: string;
    mcpServers?: readonly AcpHttpMcpServer[];
    systemPromptAppend?: string;
    signal?: AbortSignal;
    timeoutMs?: number;
  }): Promise<AcpSessionResult>;
  forkSession?(options: {
    sessionId: string;
    cwd: string;
    mcpServers?: readonly AcpHttpMcpServer[];
    messageId?: string;
    systemPromptAppend?: string;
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
  readonly toolMode?: AgyToolMode;
  getExecutionMode?: () => AgyExecutionMode;
  isHostHindsightActive?: () => boolean;
  isWrapperToolActive?: () => boolean;
  sandbox?: boolean;
  extraDirs?: readonly string[];
  binaryPath?: string;
  agentsDir?: string;
  firstResponseTimeoutMs?: number;
  isolatedIdleTtlMs?: number;
  maxMainMcpRotations?: number;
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
  getBranchEntries: () => readonly SessionEntryLike[];
  getAllEntries?: () => readonly SessionEntryLike[];
  forkSource?: AgyForkSource;
  env?: Record<string, string>;
  timeoutMs?: number;
  signal?: AbortSignal;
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

/**
 * Classify terminal ACP `stopReason` values that represent incomplete or failed
 * turns rather than normal completion. Keep messages free of retryable transport
 * keywords so deterministic protocol stops fail fast with 0 retries.
 */
export function classifyAcpStopReasonFailure(stopReason: string): string | undefined {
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

export function stableEnvFingerprint(env: Record<string, string> | undefined): string {
  if (!env) return "";
  const entries = Object.entries(env).sort(([a], [b]) => a.localeCompare(b));
  return JSON.stringify(entries);
}

export function composeSystemPromptAppend(...parts: Array<string | undefined>): string | undefined {
  const cleaned = parts
    .map((part) => (part ? sanitizeSurrogates(part).trim() : ""))
    .filter(Boolean);
  return cleaned.length > 0 ? cleaned.join("\n\n") : undefined;
}

export function buildBridgeMcpServer(name: string, url: string, token: string): AcpHttpMcpServer {
  return {
    type: "http",
    name,
    url,
    headers: token ? [{ name: "x-pi-bridge-token", value: token }] : [],
    _meta: { antigravity: { forceAllToolsEager: true } },
  };
}

export function extractBridgeCallLabel(args: JsonObject): string | undefined {
  for (const key of ["path", "file_path", "filePath", "url", "uri"]) {
    const value = args[key];
    if (typeof value === "string" && value.trim().length > 0) {
      return value.trim();
    }
  }
  return undefined;
}

export function isFatalSessionSetupError(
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

export function computeEffectiveTimeoutMs(
  requestedTimeoutMs: number | undefined,
  baseTimeoutMs = DEFAULT_FIRST_RESPONSE_TIMEOUT_MS,
): number {
  return typeof requestedTimeoutMs === "number" && requestedTimeoutMs > 0
    ? Math.min(requestedTimeoutMs, baseTimeoutMs)
    : baseTimeoutMs;
}

export function mapSessionSetupError(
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
  if (
    err instanceof Error &&
    isAcpInvalidParamsError(err) &&
    /^Unknown model ID:/i.test(err.message)
  ) {
    return new Error(
      `${err.message} Run /agy-models to refresh the list, then select a model with /model.`,
      { cause: err },
    );
  }
  if (err instanceof Error && isAgyQuotaError(err.message)) {
    return new AgyQuotaError(err.message);
  }
  return err instanceof Error ? err : new Error(String(err));
}

/**
 * Apply session config options in strict dependency order:
 * `mode -> model -> thought_level` (`model` can alter supported `thought_level` options).
 */
export async function syncSessionConfigTo(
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

/**
 * Match trailing Pi `toolResult`s against pending bridge calls on `bridge`,
 * resolving their HTTP responses and collecting any deferred media attachments.
 */
export function resolveBridgeResultsFor(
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
