import type { TextContent } from "@earendil-works/pi-ai";
import { checkAgyBinary } from "../acp/binary.ts";
import {
  type AcpContentBlock,
  type AcpHttpMcpServer,
  AcpProcessExitError,
  AcpRequestStallError,
  type AcpSessionResult,
  AgyAcpClient,
  type AgyAcpClientOptions,
  isAcpAuthRequiredError,
  isAcpInvalidParamsError,
  isAcpSessionNotFoundError,
} from "../acp/client.ts";
import { isBridgedMcpTool } from "../acp/events.ts";
import type { AgyAcpConfigOption, AgyExecutionMode } from "../acp/models.ts";
import {
  classifyAgyApiError,
  isAgyQuotaError,
  isStaleAgyModelCatalogError,
  isTransientAgyNotFoundError,
} from "../acp/quota.ts";
import { makeAbortError } from "../acp/shared.ts";
import {
  createToollessAgent,
  type PiToolsAgentHandle,
  piToolsSystemPrompt,
  resolveAgyChildEnv,
} from "../bridge/agent-files.ts";
import type { BridgeCall, BridgeCallCancelReason } from "../bridge/server.ts";
import { IsolatedTurnManager } from "./isolated-turns.ts";
import {
  BACKGROUND_ACP_TOOL_MESSAGE,
  type BridgedToolMediaBatch,
  type BridgedToolMediaItem,
  buildOrphanedToolContinuationPrompt,
  buildSeededSessionPrompt,
  buildToolMediaContinuationPrompt,
  collectTurnToolResults,
  extractTrailingSystemPromptUpdate,
  isContinuationAfterToolUse,
  type OrphanedToolResult,
  prependSystemContext,
  RETRY_AFTER_TOOL_CONTINUATION_PROMPT,
  splitToolResultMedia,
} from "./prompt.ts";
import { AgyWorkingStatusTracker } from "./render.ts";
import {
  type AgyAcpClientLike,
  AgyFirstResponseTimeoutError,
  type AgyRuntimeDeps,
  buildBridgeMcpServer,
  composeSystemPromptAppend,
  computeEffectiveTimeoutMs,
  DEFAULT_BRIDGED_TOOL_ACK_TIMEOUT_MS,
  DEFAULT_CANCEL_GRACE_MS,
  DEFAULT_FIRST_RESPONSE_TIMEOUT_MS,
  DEFAULT_SIBLING_TOOL_SETTLE_MS,
  extractBridgeCallLabel,
  isFatalSessionSetupError,
  MAX_MAIN_MCP_ROTATIONS,
  mapSessionSetupError,
  resolveBridgeResultsFor,
  type StartAuxiliaryTurnParams,
  type StartEphemeralTurnParams,
  type StartTurnParams,
  stableEnvFingerprint,
  syncSessionConfigTo,
  type TurnSessionHandle,
} from "./runtime-types.ts";
import type { AgyToolMode } from "./settings.ts";
import {
  type AgyForkSource,
  resolveAgyBranchState,
  resolveInTurnBranchState,
  type SessionEntryLike,
} from "./state.ts";
import type { AgyTurnController } from "./turn.ts";
import { createTurnGuard, runWatchedPromptTurn } from "./turn-runner.ts";

export * from "./runtime-types.ts";

const TURN_INTERRUPTED = "antigravity: turn interrupted before tool call ran.";

interface ActiveTurn {
  modelId: string;
  effort?: string;
  executionMode: AgyExecutionMode;
  controller: AgyTurnController;
  client: AgyAcpClientLike;
  sessionId: string;
  piSessionId: string;
  bridgeCallLabels: Map<string, string>;
  pendingToolMediaBatches: BridgedToolMediaBatch[];
  orphanedCallIds: Set<string>;
  interruptingReason?: string;
  noteFirstResponse: () => void;
  isFirstResponseSeen: () => boolean;
  isAbortRequested: () => boolean;
  noteBridgeCall: () => void;
  requestAbort: () => void;
  done: Promise<void>;
  getActiveAcpToolIds: () => Set<string>;
  hasActiveAcpTools: () => boolean;
  waitForBridgedToolsAck: (timeoutMs: number, signal?: AbortSignal) => Promise<boolean>;
  waitForSiblingToolSettle: (settleMs: number, signal?: AbortSignal) => Promise<void>;
}

/**
 * Owns the persistent `agy acp` child process, session/resume/fork lifecycle,
 * config synchronization (`mode -> model -> thought_level`), MCP serverName
 * rotation, bridged MCP wave loop, quota detection, and first-response watchdog.
 *
 * Implements zero custom retry loops; transient failures surface cleanly as
 * `AgyFirstResponseTimeoutError` / transport errors for Pi's native retry loop.
 */
export class AgyRuntime {
  readonly #deps: AgyRuntimeDeps;
  readonly #isolated: IsolatedTurnManager;
  #client: AgyAcpClientLike | undefined;
  #clientFingerprint: string | undefined;
  #clientWarmed = false;
  #pendingDispose: Promise<void> | undefined;
  #activeWarmup?: { done: Promise<void>; cancel: () => void };
  #setupLifetime = new AbortController();
  #toollessAgentHandle: PiToolsAgentHandle | undefined;
  #toollessAgentWritePromise: Promise<void> | undefined;
  #conversationId: string | undefined;
  #piSessionId: string | undefined;
  #openedOnClient: string | undefined;
  #mcpLoadedCatalogRevision: number | undefined;
  #mcpLoadedServerNames = new Set<string>();
  #configOptions: AgyAcpConfigOption[] | undefined;
  #sessionUserSystemPromptAppend: string | undefined;
  #turns = 0;
  #failedResumeIds = new Set<string>();
  #failedForkKeys = new Set<string>();
  #forkedFromKey: string | undefined;
  #skipHistorySeed = false;
  #lastQuotaError: string | undefined;
  #activeTurn: ActiveTurn | undefined;
  #stagedToolMedia = new Map<string, BridgedToolMediaItem>();
  #inTurnContinuation:
    | { piSessionId: string; conversationId: string; owner?: ActiveTurn }
    | undefined;

  constructor(deps: AgyRuntimeDeps) {
    this.#deps = deps;
    this.#isolated = new IsolatedTurnManager({
      deps,
      ensureToollessAgent: () => this.#ensureToollessAgent(),
    });
    this.#deps.bridge?.setOnCall((call) => this.#handleBridgeCall(call));
    this.#deps.bridge?.setOnCallCancelled((callId, reason) =>
      this.#handleBridgeCallCancelled(callId, reason),
    );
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
    return this.#deps.toolMode ?? "pi";
  }

  hasPendingBridgeCall(callId: string): boolean {
    return Boolean(this.#deps.bridge?.hasPendingCall(callId));
  }

  stageToolMedia(callId: string, item: BridgedToolMediaItem): boolean {
    if (!this.hasPendingBridgeCall(callId)) return false;
    this.#stagedToolMedia.set(callId, item);
    return true;
  }

  #clearConversation() {
    this.#conversationId = undefined;
    this.#openedOnClient = undefined;
    this.#configOptions = undefined;
    this.#sessionUserSystemPromptAppend = undefined;
    this.#turns = 0;
    this.#failedResumeIds.clear();
    this.#failedForkKeys.clear();
    this.#forkedFromKey = undefined;
    this.#skipHistorySeed = false;
  }

  async resetConversation(): Promise<void> {
    this.#clearConversation();
    this.#piSessionId = undefined;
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
    this.#clearConversation();
  }

  async dispose(): Promise<void> {
    // Setup may still be waiting for the bridge or binary, before an active turn exists.
    this.#setupLifetime.abort();
    this.#setupLifetime = new AbortController();
    this.#stagedToolMedia.clear();
    this.#inTurnContinuation = undefined;
    if (this.#activeWarmup) {
      this.#activeWarmup.cancel();
      await this.#activeWarmup.done.catch(() => {});
    }
    const active = this.#activeTurn;
    this.#activeTurn = undefined;
    if (active) {
      active.requestAbort();
      this.#deps.onWorkingStatus?.(undefined);
    }
    await Promise.all([this.#disposeClient(), this.#isolated.dispose(), this.#removeAgentFile()]);
  }

  /** Pre-start `agy acp` without creating an empty ACP conversation. */
  async warmupClient(params?: {
    env?: Record<string, string>;
    signal?: AbortSignal;
  }): Promise<void> {
    if (this.#activeTurn?.controller.isSettled) this.#activeTurn = undefined;
    if (params?.signal?.aborted || this.#activeTurn) return;
    if (this.#activeWarmup) return this.#activeWarmup.done;

    const controller = new AbortController();
    const cancel = () => controller.abort();
    const signal = params?.signal
      ? AbortSignal.any([params.signal, controller.signal])
      : controller.signal;
    const timeoutMs = this.#deps.firstResponseTimeoutMs ?? DEFAULT_FIRST_RESPONSE_TIMEOUT_MS;
    const timer = timeoutMs > 0 ? setTimeout(cancel, timeoutMs) : undefined;
    timer?.unref();
    const done = this.#warmClient(params?.env, signal, timeoutMs);
    this.#activeWarmup = { done, cancel };
    try {
      await done;
    } finally {
      clearTimeout(timer);
      this.#activeWarmup = undefined;
    }
  }

  async #warmClient(
    env: Record<string, string> | undefined,
    signal: AbortSignal,
    timeoutMs: number,
  ) {
    const { agentName, mcpServers } = await this.#ensurePiToolsAgent(signal);
    if (signal.aborted || this.#activeTurn) return;
    const client = await this.#ensureClient({ agentName, mcpServers, env, signal, timeoutMs });
    if (signal.aborted || this.#activeTurn || this.#clientWarmed || !client.listSessions) return;
    try {
      await client.listSessions({ signal, timeoutMs });
      if (this.#client === client) this.#clientWarmed = true;
    } catch (err) {
      if (isAcpAuthRequiredError(err) || isFatalSessionSetupError(err, signal, client)) {
        await this.#disposeClient(50);
      }
    }
  }

  #handleBridgeCall(call: BridgeCall): boolean | string {
    const active = this.#activeTurn;
    if (!active || active.controller.isSettled) return false;
    if (active.interruptingReason !== undefined) return active.interruptingReason;
    if (active.isAbortRequested()) return TURN_INTERRUPTED;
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

  #handleBridgeCallCancelled(callId: string, _reason: BridgeCallCancelReason): void {
    const active = this.#activeTurn;
    if (!active) return;
    const removedFromQueue = active.controller.dropBridgeCall(callId);
    if (removedFromQueue) {
      active.bridgeCallLabels.delete(callId);
      this.#stagedToolMedia.delete(callId);
      return;
    }
    if (
      active.interruptingReason !== undefined ||
      active.isAbortRequested() ||
      active.controller.isSettled
    ) {
      return;
    }
    active.orphanedCallIds.add(callId);
    active.interruptingReason =
      "antigravity: previous tool call is still executing in pi; waiting for it to finish before continuing.";
    const bridge = this.#deps.bridge;
    if (bridge) {
      for (const pendingId of bridge.pendingCallIds) {
        if (active.controller.dropBridgeCall(pendingId)) {
          active.bridgeCallLabels.delete(pendingId);
          this.#stagedToolMedia.delete(pendingId);
        } else {
          active.orphanedCallIds.add(pendingId);
        }
      }
      const cancelled = bridge.cancelPendingCalls(active.interruptingReason);
      if (cancelled > 0) {
        void bridge.flushResponses().catch(() => {});
      }
    }
    active.requestAbort();
  }

  async #disposeClient(graceMs = 2_500): Promise<void> {
    const client = this.#client;
    this.#client = undefined;
    this.#clientFingerprint = undefined;
    this.#clientWarmed = false;
    this.#openedOnClient = undefined;
    this.#mcpLoadedCatalogRevision = undefined;
    this.#mcpLoadedServerNames.clear();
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
    const pendingWrite = this.#toollessAgentWritePromise;
    const handle = this.#toollessAgentHandle;
    this.#toollessAgentHandle = undefined;
    this.#toollessAgentWritePromise = undefined;
    if (pendingWrite) await pendingWrite.catch(() => {});
    await handle?.remove().catch(() => {});
  }

  async #ensureToollessAgent(): Promise<string> {
    this.#toollessAgentHandle ??= createToollessAgent({ agentsDir: this.#deps.agentsDir });
    const handle = this.#toollessAgentHandle;
    // Share the completed write as well as any in-flight write. Retry only on failure.
    this.#toollessAgentWritePromise ??= handle.write().catch((err) => {
      if (this.#toollessAgentHandle === handle) this.#toollessAgentWritePromise = undefined;
      throw err;
    });
    await this.#toollessAgentWritePromise;
    return handle.agentName;
  }

  async #ensurePiToolsAgent(signal: AbortSignal): Promise<{
    agentName?: string;
    bridgeServerName?: string;
    mcpServers: AcpHttpMcpServer[];
  }> {
    const bridge = this.#deps.bridge;
    if (this.toolMode !== "pi") {
      return { mcpServers: [] };
    }

    const ready = this.#deps.ensureBridge ? await this.#deps.ensureBridge() : bridge?.running;
    signal.throwIfAborted();
    if (!ready || !bridge?.url) {
      throw new Error("Antigravity Pi tool bridge unavailable. Retry or restart Pi to reconnect.");
    }

    const token = this.#deps.bridgeToken ?? "";
    const bridgeServerName = bridge.mcpServerName;
    const mcpServers: AcpHttpMcpServer[] = [
      buildBridgeMcpServer(bridgeServerName, bridge.url, token),
    ];
    const agentName = await this.#ensureToollessAgent();
    return {
      agentName,
      bridgeServerName,
      mcpServers,
    };
  }

  async #ensureClient(params: {
    agentName?: string;
    mcpServers?: readonly AcpHttpMcpServer[];
    env?: Record<string, string>;
    signal: AbortSignal;
    timeoutMs: number;
  }): Promise<AgyAcpClientLike> {
    if (this.#pendingDispose) {
      await this.#pendingDispose.catch(() => {});
    }

    params.signal.throwIfAborted();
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

    const maxRotations = this.#deps.maxMainMcpRotations ?? MAX_MAIN_MCP_ROTATIONS;
    const nextServerName = params.mcpServers?.[0]?.name;
    const rotationCapReached =
      nextServerName !== undefined &&
      !this.#mcpLoadedServerNames.has(nextServerName) &&
      this.#mcpLoadedServerNames.size >= maxRotations;

    if (this.#client?.isAlive && this.#clientFingerprint === fingerprint && !rotationCapReached) {
      return this.#client;
    }

    await this.#disposeClient();
    params.signal.throwIfAborted();

    const verified = this.#deps.checkBinary
      ? await this.#deps.checkBinary(this.#deps.binaryPath, params.signal)
      : await checkAgyBinary({ binaryPath: this.#deps.binaryPath, signal: params.signal });

    params.signal.throwIfAborted();

    const clientOptions: AgyAcpClientOptions = {
      binary: verified.binary,
      cwd: this.#deps.cwd,
      agentName: params.agentName,
      extraDirs: this.#deps.extraDirs,
      sandbox: this.#deps.sandbox,
      env: effectiveEnv,
      cancelGraceMs: this.#deps.cancelGraceMs,
    };

    const client = this.#deps.createClient
      ? this.#deps.createClient(clientOptions)
      : new AgyAcpClient(clientOptions);
    this.#client = client;
    this.#clientFingerprint = fingerprint;
    this.#clientWarmed = false;
    try {
      await client.initialize({ signal: params.signal, timeoutMs: params.timeoutMs });
      params.signal.throwIfAborted();
      return client;
    } catch (err) {
      if (this.#client === client) await this.#disposeClient(50);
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

  #piContextChanged(revision: number, append: string | undefined): boolean {
    return (
      this.toolMode === "pi" &&
      this.#mcpLoadedCatalogRevision !== undefined &&
      (revision !== this.#mcpLoadedCatalogRevision ||
        append !== this.#sessionUserSystemPromptAppend)
    );
  }

  async #openOrResumeSession(
    client: AgyAcpClientLike,
    params: {
      piSessionId: string;
      branchEntries: readonly SessionEntryLike[];
      allEntries?: readonly SessionEntryLike[];
      forkSource?: AgyForkSource;
      mcpServers: readonly AcpHttpMcpServer[];
      bridgeServerName?: string;
      catalogRevision: number;
      userSystemPromptAppend?: string;
      signal: AbortSignal;
      timeoutMs: number;
    },
  ): Promise<AcpSessionResult & { reusedExisting?: boolean }> {
    const closeOpenedOnClient = async () => {
      const opened = this.#openedOnClient;
      this.#openedOnClient = undefined;
      this.#configOptions = undefined;
      if (opened && this.#client === client) {
        await client.closeSession?.(opened).catch(() => {});
        params.signal.throwIfAborted();
      }
    };

    const sessionOptions = (append: string | undefined) => ({
      cwd: this.#deps.cwd,
      mcpServers: params.mcpServers,
      systemPromptAppend: composeSystemPromptAppend(
        params.bridgeServerName ? piToolsSystemPrompt(params.bridgeServerName) : undefined,
        append,
      ),
      signal: params.signal,
      timeoutMs: params.timeoutMs,
    });

    const bind = (session: AcpSessionResult, append: string | undefined) => {
      params.signal.throwIfAborted();
      this.#conversationId = session.sessionId;
      this.#piSessionId = params.piSessionId;
      this.#openedOnClient = session.sessionId;
      this.#configOptions = session.configOptions;
      this.#sessionUserSystemPromptAppend = append;
      if (params.mcpServers.length > 0) {
        this.#mcpLoadedCatalogRevision = params.catalogRevision;
        for (const server of params.mcpServers) this.#mcpLoadedServerNames.add(server.name);
      }
    };

    // Pi can replace the entire leading system message without a trailing delta.
    // A resume replaces the ACP append, including when Pi removes an override.
    const sessionStale = this.#piContextChanged(
      params.catalogRevision,
      params.userSystemPromptAppend,
    );
    const resumeAppend = () =>
      this.toolMode === "pi"
        ? params.userSystemPromptAppend
        : (this.#sessionUserSystemPromptAppend ?? params.userSystemPromptAppend);

    const tryResume = async (
      candidateId: string,
      markerTurns?: number,
      preserveForkKey = false,
    ): Promise<AcpSessionResult | undefined> => {
      try {
        const append = resumeAppend();
        const resumed = await client.resumeSession({
          ...sessionOptions(append),
          sessionId: candidateId,
        });
        const samePrevious = this.#conversationId === candidateId;
        bind(resumed, append);
        if (!preserveForkKey) this.#forkedFromKey = undefined;
        if (markerTurns !== undefined) {
          this.#turns = samePrevious ? Math.max(this.#turns, markerTurns) : markerTurns;
        }
        return resumed;
      } catch (err) {
        if (isFatalSessionSetupError(err, params.signal, client)) throw err;
        return undefined;
      }
    };

    const tryFork = async (source: AgyForkSource, forkKey: string) => {
      if (!client.forkSession) return;
      try {
        const append = resumeAppend();
        const forked = await client.forkSession({
          ...sessionOptions(append),
          sessionId: source.conversationId,
          messageId: source.messageId,
        });
        bind(forked, append);
        this.#turns = source.turns;
        this.#forkedFromKey = forkKey;
        return forked;
      } catch (err) {
        if (isFatalSessionSetupError(err, params.signal, client)) throw err;
        return undefined;
      }
    };

    const createNewSession = async () => {
      this.#conversationId = undefined;
      this.#turns = 0;
      this.#forkedFromKey = undefined;
      const created = await client.newSession(sessionOptions(params.userSystemPromptAppend));
      bind(created, params.userSystemPromptAppend);
      return created;
    };

    if (this.#piSessionId && this.#piSessionId !== params.piSessionId) {
      this.#inTurnContinuation = undefined;
      await closeOpenedOnClient();
      this.#clearConversation();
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
          this.#piSessionId === params.piSessionId &&
          !sessionStale
        ) {
          this.#turns = Math.max(1, this.#turns);
          return { sessionId: convId, configOptions: this.#configOptions, reusedExisting: true };
        }
        if (!this.#failedResumeIds.has(convId)) {
          if (this.#openedOnClient && this.#openedOnClient !== convId) {
            await closeOpenedOnClient();
          }
          const resumed = await tryResume(convId, Math.max(1, this.#turns));
          if (resumed) return resumed;
          this.#failedResumeIds.add(convId);
        }
        this.#inTurnContinuation = undefined;
        await closeOpenedOnClient();
        return createNewSession();
      }
      this.#inTurnContinuation = undefined;
    }

    const tryReuseOpenedSession = async (options?: {
      requireZeroTurns?: boolean;
      preserveForkKey?: boolean;
      allowSessionRefresh?: boolean;
    }): Promise<(AcpSessionResult & { reusedExisting?: boolean }) | undefined> => {
      if (
        !this.#openedOnClient ||
        this.#client !== client ||
        this.#piSessionId !== params.piSessionId ||
        (options?.requireZeroTurns && this.#turns !== 0)
      ) {
        return undefined;
      }
      if (!sessionStale) {
        return {
          sessionId: this.#openedOnClient,
          configOptions: this.#configOptions,
          reusedExisting: true,
        };
      }
      if (options?.allowSessionRefresh === false) {
        return undefined;
      }
      return tryResume(this.#openedOnClient, undefined, options?.preserveForkKey);
    };

    const resolvedBranch = resolveAgyBranchState(
      params.piSessionId,
      this.#deps.cwd,
      params.branchEntries,
      params.allEntries,
    );
    const branchState =
      params.forkSource &&
      (resolvedBranch.status === "invalidated" || resolvedBranch.status === "none")
        ? ({ status: "fork", source: params.forkSource } as const)
        : resolvedBranch;

    this.#skipHistorySeed = branchState.status === "reset";

    // Resuming or forking can retain the original agent's tool environment.
    // For unknown (legacy) or different modes, seed from Pi history instead.
    if (
      (branchState.status === "active" && branchState.state.toolMode !== this.toolMode) ||
      (branchState.status === "fork" && branchState.source.toolMode !== this.toolMode)
    ) {
      await closeOpenedOnClient();
      return createNewSession();
    }

    switch (branchState.status) {
      case "active": {
        const markerId = branchState.state.conversationId;
        if (this.#failedResumeIds.has(markerId)) {
          if (this.#openedOnClient && this.#client === client && !sessionStale) {
            return {
              sessionId: this.#openedOnClient,
              configOptions: this.#configOptions,
              reusedExisting: true,
            };
          }
          if (this.#openedOnClient && this.#openedOnClient !== this.#conversationId) {
            await closeOpenedOnClient();
          }
          if (this.#conversationId && this.#conversationId !== markerId) {
            const resumed = await tryResume(this.#conversationId);
            if (resumed) return resumed;
            await closeOpenedOnClient();
          }
          break;
        }

        if (this.#openedOnClient === markerId && this.#client === client && !sessionStale) {
          this.#turns = Math.max(this.#turns, branchState.state.turns);
          return { sessionId: markerId, configOptions: this.#configOptions, reusedExisting: true };
        }
        if (this.#openedOnClient && this.#openedOnClient !== markerId) {
          await closeOpenedOnClient();
        }
        const resumed = await tryResume(markerId, branchState.state.turns);
        if (resumed) return resumed;
        await closeOpenedOnClient();
        this.#failedResumeIds.add(markerId);
        break;
      }

      case "fork": {
        const forkKey = `${branchState.source.conversationId}:${branchState.source.messageId}`;
        if (this.#forkedFromKey === forkKey) {
          const reused = await tryReuseOpenedSession({ preserveForkKey: true });
          if (reused) return reused;
        }
        if (!this.#failedForkKeys.has(forkKey)) {
          if (this.#openedOnClient) {
            await closeOpenedOnClient();
          }
          const forked = await tryFork(branchState.source, forkKey);
          if (forked) return forked;
          this.#failedForkKeys.add(forkKey);
        }
        const reused = await tryReuseOpenedSession({ requireZeroTurns: true });
        if (reused) return reused;
        await closeOpenedOnClient();
        break;
      }

      case "invalidated":
      case "reset": {
        const reused = await tryReuseOpenedSession({ requireZeroTurns: true });
        if (reused) return reused;
        await closeOpenedOnClient();
        break;
      }

      case "none": {
        const reused = await tryReuseOpenedSession({ allowSessionRefresh: false });
        if (reused) return reused;
        if (this.#openedOnClient && this.#openedOnClient !== this.#conversationId) {
          await closeOpenedOnClient();
          if (this.#turns === 0) {
            this.#conversationId = undefined;
          }
        }
        if (this.#conversationId && this.#piSessionId === params.piSessionId) {
          const resumed = await tryResume(this.#conversationId);
          if (resumed) return resumed;
          await closeOpenedOnClient();
        }
        break;
      }
    }

    return createNewSession();
  }

  async #prepareConfiguredSession(
    params: StartTurnParams,
    executionMode: AgyExecutionMode,
    signal: AbortSignal,
    deadlineMs: number,
  ) {
    const remainingMs = () => Math.max(1, deadlineMs - Date.now());
    const branchEntries = params.getBranchEntries();
    const allEntries = params.getAllEntries?.();
    if (this.toolMode === "pi") {
      if (params.tools !== undefined) {
        this.#deps.bridge?.setTools(params.tools);
      } else {
        this.#deps.bridge?.refreshTools();
      }
    }
    const { agentName, bridgeServerName, mcpServers } = await this.#ensurePiToolsAgent(signal);
    const catalogRevision = mcpServers.length ? (this.#deps.bridge?.catalogRevision ?? 0) : 0;
    const client = await this.#ensureClient({
      agentName,
      mcpServers,
      env: params.env,
      signal,
      timeoutMs: remainingMs(),
    });
    const open = () =>
      this.#openOrResumeSession(client, {
        piSessionId: params.sessionId,
        branchEntries,
        allEntries,
        forkSource: params.forkSource,
        mcpServers,
        bridgeServerName,
        catalogRevision,
        userSystemPromptAppend: params.systemPromptAppend,
        signal,
        timeoutMs: remainingMs(),
      });
    const configure = async (session: AcpSessionResult) => {
      const options = await syncSessionConfigTo(
        client,
        session.sessionId,
        { modelId: params.modelId, effort: params.effort, executionMode },
        session.configOptions,
        { signal, timeoutMs: remainingMs() },
      );
      signal.throwIfAborted();
      this.#configOptions = options;
    };
    try {
      let session = await open();
      try {
        await configure(session);
      } catch (err) {
        if (!isAcpSessionNotFoundError(err) || signal.aborted) throw err;
        this.#clearStaleOpenedSession(session.sessionId);
        if (!session.reusedExisting || !client.isAlive) throw err;
        session = await open();
        await configure(session);
      }
      return { client, sessionId: session.sessionId, bridgeServerName };
    } catch (err) {
      if (this.#client === client && isFatalSessionSetupError(err, signal, client)) {
        await this.#disposeClient(50);
      }
      throw err;
    }
  }

  async #openTurnSession(
    params: StartTurnParams,
    executionMode: AgyExecutionMode,
    effectiveTimeoutMs: number,
    lifetime: AbortSignal,
  ): Promise<{
    client: AgyAcpClientLike;
    sessionId: string;
    bridgeServerName?: string;
    remainingWatchdogMs: number;
  }> {
    const deadlineMs = Date.now() + effectiveTimeoutMs;
    // Bound the entire foreground setup, including any outstanding background warmup.
    // Never pass this deadline to the running prompt or Pi's tools.
    const timeout = new AbortController();
    const timer = setTimeout(() => timeout.abort(), Math.ceil(effectiveTimeoutMs));
    timer.unref();
    const signal = AbortSignal.any(
      params.signal ? [params.signal, timeout.signal, lifetime] : [timeout.signal, lifetime],
    );
    try {
      signal.throwIfAborted();
      const warmup = this.#activeWarmup;
      if (warmup) {
        signal.addEventListener("abort", warmup.cancel, { once: true });
        await warmup.done.catch(() => {});
        signal.removeEventListener("abort", warmup.cancel);
        signal.throwIfAborted();
      }
      const configured = await this.#prepareConfiguredSession(
        params,
        executionMode,
        signal,
        deadlineMs,
      );
      signal.throwIfAborted();
      return {
        ...configured,
        remainingWatchdogMs: Math.max(1, deadlineMs - Date.now()),
      };
    } catch (err) {
      lifetime.throwIfAborted();
      if (timeout.signal.aborted || err instanceof AcpRequestStallError) {
        if (this.#turns === 0) this.#conversationId = undefined;
        if (!params.signal?.aborted) throw new AgyFirstResponseTimeoutError(effectiveTimeoutMs);
      }
      if (err instanceof Error && isAgyQuotaError(err.message)) {
        this.#lastQuotaError = err.message;
      }
      throw mapSessionSetupError(err, effectiveTimeoutMs, params.signal);
    } finally {
      clearTimeout(timer);
    }
  }

  async #interruptActiveTurn(
    active: ActiveTurn,
    options?: {
      messages?: StartTurnParams["messages"];
      samePiSession?: boolean;
      allowImages?: boolean;
      outMediaBatches?: BridgedToolMediaBatch[];
      stagedMedia?: Map<string, BridgedToolMediaItem>;
      signal?: AbortSignal;
    },
  ): Promise<void> {
    const interruptReason = active.interruptingReason ?? TURN_INTERRUPTED;
    active.interruptingReason = interruptReason;

    let graceTimer: ReturnType<typeof setTimeout> | undefined;
    let onAbort: (() => void) | undefined;

    try {
      const bridge = this.#deps.bridge;
      const resolvedCount =
        options?.samePiSession && options.messages
          ? resolveBridgeResultsFor(bridge, options.messages, {
              allowImages: options.allowImages,
              labels: active.bridgeCallLabels,
              outMediaBatches: options.outMediaBatches,
              stagedMedia: options.stagedMedia,
            })
          : 0;
      if (bridge) {
        for (const pendingId of bridge.pendingCallIds) {
          active.controller.dropBridgeCall(pendingId);
        }
      }
      const cancelledCount = bridge?.cancelPendingCalls(interruptReason) ?? 0;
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
      let timedOutOrAborted = false;

      const racePromises: Array<Promise<"done" | "stop">> = [
        active.done.then(() => "done" as const),
      ];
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

      const outcome = timedOutOrAborted ? "stop" : await Promise.race(racePromises);
      if (outcome === "stop" || timedOutOrAborted) {
        await this.#disposeClient(50);
      }
    } finally {
      if (this.#activeTurn === active) {
        this.#activeTurn = undefined;
      }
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
    if (!active || active.controller.isSettled) {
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
    const lifetime = this.#setupLifetime.signal;
    const active = this.#activeTurn;
    const allowImages = params.allowImages ?? true;
    let continuationMediaBatches: BridgedToolMediaBatch[] = [];
    const continuationOrphanedResults: OrphanedToolResult[] = [];
    const executionMode = params.executionMode ?? this.#deps.getExecutionMode?.() ?? "default";
    let requestChanged = false;

    // 1. Continuation wave: attach to an active or settled-but-unconsumed turn ONLY when trailing messages are tool results.
    if (active) {
      const samePiSession = active.piSessionId === params.sessionId;
      const hasOrphanedCalls =
        samePiSession && !active.controller.isConsumed && active.orphanedCallIds.size > 0;
      const canContinue =
        samePiSession &&
        !active.controller.isConsumed &&
        isContinuationAfterToolUse(params.messages);
      if (hasOrphanedCalls) {
        const orphanedIds = new Set(active.orphanedCallIds);
        active.orphanedCallIds.clear();
        const orphanedMediaBatches = [...active.pendingToolMediaBatches];
        active.pendingToolMediaBatches.length = 0;

        for (const item of collectTurnToolResults(params.messages, orphanedIds)) {
          const staged = this.#stagedToolMedia.get(item.callId);
          if (staged) this.#stagedToolMedia.delete(item.callId);
          const label = active.bridgeCallLabels.get(item.callId);
          const { mcpContent, mediaBatch } = splitToolResultMedia(item, {
            allowMedia: allowImages,
            label,
            stagedMedia: staged,
          });
          if (mediaBatch) {
            orphanedMediaBatches.push(mediaBatch);
          }
          const text = mcpContent
            .filter((block): block is TextContent => block.type === "text")
            .map((block) => block.text)
            .join("\n");
          continuationOrphanedResults.push({
            callId: item.callId,
            name: item.name,
            ...(label ? { label } : {}),
            text,
            isError: item.isError,
          });
        }

        const continueConversationId =
          this.#turns > 0 || active.isFirstResponseSeen() ? active.sessionId : undefined;
        await this.#interruptActiveTurn(active, {
          messages: params.messages,
          samePiSession: true,
          allowImages,
          outMediaBatches: orphanedMediaBatches,
          stagedMedia: this.#stagedToolMedia,
          signal: params.signal,
        });
        this.#inTurnContinuation = continueConversationId
          ? { piSessionId: params.sessionId, conversationId: continueConversationId }
          : undefined;
        continuationMediaBatches = orphanedMediaBatches;
      } else if (canContinue) {
        // Pi has finished the tool batch and projected the next model request.
        // Apply that snapshot before releasing results, never midway through the batch.
        const bridge = this.#deps.bridge;
        if (this.toolMode === "pi" && bridge) {
          if (params.tools) bridge.setTools(params.tools);
          requestChanged =
            params.prompt.length > 0 ||
            params.modelId !== active.modelId ||
            params.effort !== active.effort ||
            executionMode !== active.executionMode ||
            this.#piContextChanged(bridge.catalogRevision, params.systemPromptAppend);
        }
        const activeToolsBeforeAck = active.getActiveAcpToolIds();
        resolveBridgeResultsFor(this.#deps.bridge, params.messages, {
          allowImages,
          labels: active.bridgeCallLabels,
          outMediaBatches: active.pendingToolMediaBatches,
          stagedMedia: this.#stagedToolMedia,
        });
        // A changed request needs a new ACP prompt on the same session, just
        // like media. Keep the normal wave fast path and drain siblings first.
        if (
          (!requestChanged && active.pendingToolMediaBatches.length === 0) ||
          active.controller.isSettled ||
          (bridge?.pendingCount ?? 0) > 0
        ) {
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
          this.#turns > 0 || active.isFirstResponseSeen() ? active.sessionId : undefined;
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
          samePiSession && (this.#turns > 0 || active.isFirstResponseSeen())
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

    const effectiveTimeoutMs = computeEffectiveTimeoutMs(
      params.timeoutMs,
      this.#deps.firstResponseTimeoutMs,
    );

    // 2. Fresh ACP prompt turn.
    const { client, sessionId, bridgeServerName, remainingWatchdogMs } =
      await this.#openTurnSession(params, executionMode, effectiveTimeoutMs, lifetime);
    lifetime.throwIfAborted();

    const guard = createTurnGuard(params.signal);
    const { controller, acpTools, quotaTracker, noteFirstResponse, isFirstResponseSeen } = guard;
    const workingTracker = new AgyWorkingStatusTracker();
    let lastWorkingStatus: string | undefined;

    const setWorkingStatus = (next: string | undefined) => {
      if (next === lastWorkingStatus || this.#activeTurn !== activeTurn) return;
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
    const isActiveTool = (tool: { status: string; finishedEmitted: boolean }) =>
      (tool.status === "in_progress" || tool.status === "pending") && !tool.finishedEmitted;
    const isInProgressBridgedTool = (tool: {
      status: string;
      finishedEmitted: boolean;
      title?: string;
      name?: string;
    }) =>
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
      modelId: params.modelId,
      effort: params.effort,
      executionMode,
      controller,
      client,
      sessionId,
      piSessionId: params.sessionId,
      bridgeCallLabels: new Map(),
      pendingToolMediaBatches: [],
      orphanedCallIds: new Set(),
      noteFirstResponse,
      isFirstResponseSeen,
      isAbortRequested: () => guard.promptAbort.signal.aborted,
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

    // Esc can end Pi's stream before session/prompt acknowledges cancellation.
    // Keep the turn reachable by agent_end until both sides have finished.
    const releaseIfDone = () => {
      if (this.#activeTurn === activeTurn && controller.isConsumed && controller.isSettled) {
        this.#activeTurn = undefined;
      }
    };

    guard.armWatchdog(remainingWatchdogMs, () => {
      guard.disarm();
      setWorkingStatus(undefined);
      if (this.#activeTurn === activeTurn) this.#activeTurn = undefined;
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
      // A retired worker's late reply must not overwrite the next turn's checkpoint.
      if (turnRecorded || this.#activeTurn !== activeTurn) return;
      if (this.#client !== client || !client.isAlive) return;
      if (requireFirstResponse && !isFirstResponseSeen()) return;
      turnRecorded = true;
      this.#turns += 1;
      this.#deps.onPersistedState?.({
        version: 1,
        kind: "conversation",
        toolMode,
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
      if (this.#deps.isWrapperToolActive?.() === false) return;
      for (const [callId, tool] of acpTools.entries()) {
        if (
          tool.status !== "in_progress" ||
          tool.finishedEmitted ||
          isBridgedMcpTool(tool, bridgeServerName)
        ) {
          continue;
        }
        controller.pushActivity({
          type: "tool_done",
          callId,
          title: tool.title,
          ...(tool.name ? { name: tool.name } : {}),
          ...(tool.kind ? { kind: tool.kind } : {}),
          ...(tool.locations ? { locations: tool.locations } : {}),
          ...(tool.rawInput ? { rawInput: tool.rawInput } : {}),
          output: tool.output
            ? `${BACKGROUND_ACP_TOOL_MESSAGE}\n${tool.output}`
            : BACKGROUND_ACP_TOOL_MESSAGE,
        });
      }
    };

    const shouldSeedHistory = this.#turns === 0 && !this.#skipHistorySeed && !params.promptReplaced;
    this.#skipHistorySeed = false;

    const toolMode = this.toolMode;
    const customSys =
      this.#turns === 0 || toolMode === "pi"
        ? undefined
        : extractTrailingSystemPromptUpdate(params.messages, { omitPiToolSections: true });
    const hasToolContinuationFallback =
      continuationOrphanedResults.length === 0 &&
      continuationMediaBatches.length === 0 &&
      params.prompt.length === 0 &&
      !params.promptReplaced &&
      isContinuationAfterToolUse(params.messages);
    const livePrompt: AcpContentBlock[] =
      continuationOrphanedResults.length > 0
        ? buildOrphanedToolContinuationPrompt(
            continuationOrphanedResults,
            continuationMediaBatches,
            params.prompt,
          )
        : continuationMediaBatches.length > 0
          ? buildToolMediaContinuationPrompt(continuationMediaBatches, params.prompt)
          : hasToolContinuationFallback
            ? [
                {
                  type: "text",
                  text: requestChanged
                    ? "Pi updated the session context. Continue the current task from the completed tool results using the current instructions and tools."
                    : RETRY_AFTER_TOOL_CONTINUATION_PROMPT,
                },
              ]
            : params.prompt;

    const hasSynthesizedTrailingPrompt =
      continuationOrphanedResults.length > 0 ||
      continuationMediaBatches.length > 0 ||
      hasToolContinuationFallback;
    let outboundPrompt: AcpContentBlock[];
    if (shouldSeedHistory) {
      const seeded = buildSeededSessionPrompt(params.messages, {
        allowImages,
        ...(hasSynthesizedTrailingPrompt ? { trailingPrompt: livePrompt } : {}),
      });
      outboundPrompt = seeded.length > 0 ? seeded : prependSystemContext(livePrompt, customSys);
    } else {
      outboundPrompt = prependSystemContext(livePrompt, customSys);
    }

    // Fire `session/prompt` asynchronously while `streamSimple` consumes `controller.drainWave()`.
    activeTurn.done = runWatchedPromptTurn({
      client,
      sessionId,
      outboundPrompt,
      guard,
      onDelta: notifySiblingWaiters,
      onToolActivity: (activity) => {
        quotaTracker.noteToolActivity();
        if (!isBridgedMcpTool(activity, bridgeServerName)) {
          setWorkingStatus(workingTracker.onActivity(activity));
          if (activity.type === "tool_start" || (this.#deps.isWrapperToolActive?.() ?? true)) {
            controller.pushActivity(activity);
          }
        }
        notifyAckWaiters();
        if (hasActiveAcpTools()) {
          notifySiblingWaiters();
        }
      },
      onConfigOptionsUpdate: (configOptions) => {
        if (this.#openedOnClient === sessionId && this.#client === client) {
          this.#configOptions = configOptions;
        }
      },
      onBeforeExit: () => {
        clearOwnedInTurnContinuation();
        setWorkingStatus(undefined);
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
        // Let Pi own the retry budget. Never promote a crash after a tool or
        // streamed response, or in native mode where agy can act independently.
        if (toolMode === "pi" && !isFirstResponseSeen() && error instanceof AcpProcessExitError) {
          return new Error(`ACP connection closed before the first response: ${error.message}`);
        }
        return undefined;
      },
      onSettled: releaseIfDone,
      onFinally: () => {
        notifyAckWaiters();
        notifySiblingWaiters();
      },
    });

    return {
      controller,
      signalTurnAbort: guard.requestAbort,
      onConsumed: releaseIfDone,
    };
  }

  /** Run a stateless, toolless one-off request on a leased isolated ACP worker. */
  startEphemeralTurn(params: StartEphemeralTurnParams): Promise<TurnSessionHandle> {
    return this.#isolated.startEphemeralTurn(params);
  }

  /** True when `messages` ends with `toolResult`s matching an active auxiliary turn's bridge calls. */
  matchesAuxiliaryTurn(messages: StartAuxiliaryTurnParams["messages"]): boolean {
    return this.#isolated.matchesAuxiliaryTurn(messages);
  }

  /** Run or continue an isolated, tool-bridged one-off turn on a leased worker. */
  startOrContinueAuxiliaryTurn(params: StartAuxiliaryTurnParams): Promise<TurnSessionHandle> {
    return this.#isolated.startOrContinueAuxiliaryTurn(params);
  }
}
