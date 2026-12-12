import { randomUUID } from "node:crypto";
import type { TranscriptContext } from "@earendil-works/pi-ai";
import { checkAgyBinary } from "../acp/binary.ts";
import { type AcpHttpMcpServer, AgyAcpClient, type AgyAcpClientOptions } from "../acp/client.ts";
import { isBridgedMcpTool } from "../acp/events.ts";
import { makeAbortError } from "../acp/shared.ts";
import {
  auxToolsSystemPrompt,
  resolveAgyChildEnv,
  TOOLLESS_SYSTEM_PROMPT,
} from "../bridge/agent-files.ts";
import { AgyPiBridge } from "../bridge/server.ts";
import { collectTurnToolResults } from "./prompt.ts";
import {
  type AgyAcpClientLike,
  AgyFirstResponseTimeoutError,
  type AgyRuntimeDeps,
  buildBridgeMcpServer,
  composeSystemPromptAppend,
  computeEffectiveTimeoutMs,
  DEFAULT_ISOLATED_IDLE_TTL_MS,
  MAX_ISOLATED_AUX_SERVERS,
  mapSessionSetupError,
  resolveBridgeResultsFor,
  type StartAuxiliaryTurnParams,
  type StartEphemeralTurnParams,
  stableEnvFingerprint,
  syncSessionConfigTo,
  type TurnSessionHandle,
} from "./runtime-types.ts";
import type { AgyTurnController } from "./turn.ts";
import { createTurnGuard, runWatchedPromptTurn } from "./turn-runner.ts";

interface AuxiliaryTurn {
  controller: AgyTurnController;
  bridge: AgyPiBridge;
  requestAbort: () => void;
  cleanup: () => Promise<void>;
  promptDone: boolean;
}

interface IdleIsolatedWorker {
  client: AgyAcpClientLike;
  envFingerprint: string;
  auxServerCount: number;
  timer?: ReturnType<typeof setTimeout>;
}

/**
 * Manages isolated ephemeral (toolless) and auxiliary (isolated MCP bridge)
 * ACP turns backed by a single-occupancy leased idle worker pool.
 */
export class IsolatedTurnManager {
  readonly #deps: AgyRuntimeDeps;
  readonly #ensureToollessAgent: () => Promise<string>;
  #idleIsolatedWorker: IdleIsolatedWorker | undefined;
  #auxTurns = new Set<AuxiliaryTurn>();
  #ephemeralStops = new Set<() => Promise<void>>();
  #lifetime = new AbortController();

  #setupSignal(signal?: AbortSignal): AbortSignal {
    const lifetime = this.#lifetime.signal;
    return signal ? AbortSignal.any([signal, lifetime]) : lifetime;
  }

  constructor(options: { deps: AgyRuntimeDeps; ensureToollessAgent: () => Promise<string> }) {
    this.#deps = options.deps;
    this.#ensureToollessAgent = options.ensureToollessAgent;
  }

  /** Release both parked and leased workers, including toolless requests. */
  async dispose(): Promise<void> {
    this.#lifetime.abort();
    this.#lifetime = new AbortController();
    const idleDispose = this.#disposeIdleIsolatedWorker();
    const auxCleanups = [...this.#auxTurns].map((aux) => {
      try {
        aux.requestAbort();
      } catch {
        // Best-effort abort.
      }
      return aux.cleanup().catch(() => {});
    });
    this.#auxTurns.clear();
    const ephemeralCleanups = [...this.#ephemeralStops].map((stop) => stop());
    this.#ephemeralStops.clear();
    await Promise.all([idleDispose, ...auxCleanups, ...ephemeralCleanups]);
  }

  async #disposeIdleIsolatedWorker(graceMs = 2_500): Promise<void> {
    const idle = this.#idleIsolatedWorker;
    this.#idleIsolatedWorker = undefined;
    if (!idle) return;
    if (idle.timer) clearTimeout(idle.timer);
    await idle.client.dispose(graceMs).catch(() => {});
  }

  async #acquireIsolatedClient(params: {
    env?: Record<string, string>;
    signal?: AbortSignal;
    timeoutMs?: number;
    isAux: boolean;
  }): Promise<{
    client: AgyAcpClientLike;
    envFingerprint: string;
    auxServerCount: number;
  }> {
    const effectiveEnv = resolveAgyChildEnv({
      hostHindsightActive: this.#deps.isHostHindsightActive?.(),
      env: params.env,
    });
    const envFingerprint = stableEnvFingerprint(effectiveEnv);

    const idle = this.#idleIsolatedWorker;
    if (
      idle?.client.isAlive &&
      idle.envFingerprint === envFingerprint &&
      (!params.isAux || idle.auxServerCount < MAX_ISOLATED_AUX_SERVERS)
    ) {
      this.#idleIsolatedWorker = undefined;
      if (idle.timer) clearTimeout(idle.timer);
      return {
        client: idle.client,
        envFingerprint,
        auxServerCount: idle.auxServerCount,
      };
    }

    const [agentName, verified] = await Promise.all([
      this.#ensureToollessAgent(),
      this.#deps.checkBinary
        ? this.#deps.checkBinary(this.#deps.binaryPath, params.signal)
        : checkAgyBinary({ binaryPath: this.#deps.binaryPath, signal: params.signal }),
    ]);

    if (params.signal?.aborted) {
      throw makeAbortError("Antigravity turn aborted.");
    }

    const clientOptions: AgyAcpClientOptions = {
      binary: verified.binary,
      cwd: this.#deps.cwd,
      agentName,
      extraDirs: this.#deps.extraDirs,
      sandbox: this.#deps.sandbox,
      env: effectiveEnv,
      cancelGraceMs: this.#deps.cancelGraceMs,
    };
    const client = this.#deps.createClient
      ? this.#deps.createClient(clientOptions)
      : new AgyAcpClient(clientOptions);
    try {
      await client.initialize({ signal: params.signal, timeoutMs: params.timeoutMs });
      return { client, envFingerprint, auxServerCount: 0 };
    } catch (err) {
      await client.dispose(50).catch(() => {});
      throw err;
    }
  }

  async #releaseIsolatedClient(params: {
    client: AgyAcpClientLike;
    envFingerprint: string;
    auxServerCount: number;
    isAux: boolean;
    reusable: boolean;
    disposeGraceMs?: number;
  }): Promise<void> {
    const ttlMs = this.#deps.isolatedIdleTtlMs ?? DEFAULT_ISOLATED_IDLE_TTL_MS;
    const nextAuxCount = params.auxServerCount + (params.isAux ? 1 : 0);
    const canPark =
      params.reusable &&
      params.client.isAlive &&
      ttlMs > 0 &&
      !this.#idleIsolatedWorker &&
      nextAuxCount < MAX_ISOLATED_AUX_SERVERS;

    if (canPark) {
      const entry: IdleIsolatedWorker = {
        client: params.client,
        envFingerprint: params.envFingerprint,
        auxServerCount: nextAuxCount,
      };
      entry.timer = setTimeout(() => {
        if (this.#idleIsolatedWorker !== entry) return;
        this.#idleIsolatedWorker = undefined;
        void entry.client.dispose(2_500).catch(() => {});
      }, ttlMs);
      entry.timer.unref?.();
      this.#idleIsolatedWorker = entry;
      return;
    }

    await params.client.dispose(params.disposeGraceMs ?? 2_500).catch(() => {});
  }

  async #openIsolatedSession(params: {
    modelId: string;
    effort?: string;
    mcpServers: readonly AcpHttpMcpServer[];
    systemPromptAppend?: string;
    env?: Record<string, string>;
    signal?: AbortSignal;
    effectiveTimeoutMs: number;
    isAux: boolean;
  }): Promise<{
    client: AgyAcpClientLike;
    sessionId: string;
    remainingWatchdogMs: number;
    envFingerprint: string;
    auxServerCount: number;
  }> {
    const deadlineMs =
      params.effectiveTimeoutMs > 0 ? Date.now() + params.effectiveTimeoutMs : undefined;
    const remainingMs = () =>
      deadlineMs !== undefined ? Math.max(1, deadlineMs - Date.now()) : undefined;

    const setupStartedAt = Date.now();
    let leased:
      | {
          client: AgyAcpClientLike;
          envFingerprint: string;
          auxServerCount: number;
        }
      | undefined;
    try {
      leased = await this.#acquireIsolatedClient({
        env: params.env,
        signal: params.signal,
        timeoutMs: remainingMs(),
        isAux: params.isAux,
      });
      const created = await leased.client.newSession({
        cwd: this.#deps.cwd,
        mcpServers: params.mcpServers,
        ...(params.systemPromptAppend !== undefined
          ? { systemPromptAppend: params.systemPromptAppend }
          : {}),
        signal: params.signal,
        timeoutMs: remainingMs(),
      });
      params.signal?.throwIfAborted();
      await syncSessionConfigTo(
        leased.client,
        created.sessionId,
        { modelId: params.modelId, effort: params.effort, executionMode: "default" },
        created.configOptions,
        { signal: params.signal, timeoutMs: remainingMs() },
      );
      return {
        client: leased.client,
        sessionId: created.sessionId,
        remainingWatchdogMs: Math.max(
          1,
          params.effectiveTimeoutMs - Math.max(0, Date.now() - setupStartedAt),
        ),
        envFingerprint: leased.envFingerprint,
        auxServerCount: leased.auxServerCount,
      };
    } catch (err) {
      if (leased) {
        await leased.client.dispose(50).catch(() => {});
      }
      throw mapSessionSetupError(err, params.effectiveTimeoutMs, params.signal);
    }
  }

  /** Run a stateless, toolless one-off request on a leased isolated ACP worker. */
  async startEphemeralTurn(params: StartEphemeralTurnParams): Promise<TurnSessionHandle> {
    const signal = this.#setupSignal(params.signal);
    if (signal.aborted) {
      throw makeAbortError("Antigravity turn aborted.");
    }

    const effectiveTimeoutMs = computeEffectiveTimeoutMs(
      params.timeoutMs,
      this.#deps.firstResponseTimeoutMs,
    );

    const systemPromptAppend = composeSystemPromptAppend(
      TOOLLESS_SYSTEM_PROMPT,
      params.systemPromptAppend,
    );
    const { client, sessionId, remainingWatchdogMs, envFingerprint, auxServerCount } =
      await this.#openIsolatedSession({
        modelId: params.modelId,
        effort: params.effort,
        mcpServers: [],
        systemPromptAppend,
        env: params.env,
        signal,
        effectiveTimeoutMs,
        isAux: false,
      });

    let completedCleanly = false;
    let releasePromise: Promise<void> | undefined;
    const releaseOnce = (reusable: boolean, disposeGraceMs = 2_500): Promise<void> => {
      releasePromise ??= this.#releaseIsolatedClient({
        client,
        envFingerprint,
        auxServerCount,
        isAux: false,
        reusable: reusable && !signal.aborted,
        disposeGraceMs,
      });
      return releasePromise;
    };

    if (signal.aborted) {
      await releaseOnce(false, 50);
      throw makeAbortError("Antigravity turn aborted.");
    }
    const guard = createTurnGuard(params.signal);
    const stop = () => {
      guard.requestAbort();
      return releaseOnce(false, 50);
    };
    this.#ephemeralStops.add(stop);
    guard.armWatchdog(remainingWatchdogMs, () => {
      try {
        client.cancelSession(sessionId);
      } catch {
        // Best-effort cancel before hard client disposal.
      }
      void releaseOnce(false, 50);
      guard.controller.fail(new AgyFirstResponseTimeoutError(effectiveTimeoutMs));
    });

    void runWatchedPromptTurn({
      client,
      sessionId,
      outboundPrompt: params.prompt,
      guard,
      onCompleted: () => {
        completedCleanly = true;
      },
      onFinally: async () => {
        if (!releasePromise) await client.closeSession?.(sessionId).catch(() => {});
        this.#ephemeralStops.delete(stop);
        await releaseOnce(
          completedCleanly && !guard.isTimedOut() && !guard.promptAbort.signal.aborted,
          2_500,
        );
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

  /** Run or continue an isolated, tool-bridged one-off turn (e.g. Watchdog or subagent). */
  async startOrContinueAuxiliaryTurn(params: StartAuxiliaryTurnParams): Promise<TurnSessionHandle> {
    const existing = this.#findMatchingAuxiliaryTurn(params.messages);
    if (existing) {
      resolveBridgeResultsFor(existing.bridge, params.messages, { allowImages: false });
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

    const signal = this.#setupSignal(params.signal);
    if (signal.aborted) {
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

    const systemPromptAppend = composeSystemPromptAppend(
      auxToolsSystemPrompt(auxServerName),
      params.systemPromptAppend,
    );

    let activeClient: AgyAcpClientLike;
    let sessionId: string;
    let remainingWatchdogMs: number;
    let envFingerprint: string;
    let auxServerCount: number;
    try {
      await auxBridge.start();
      signal.throwIfAborted();
      if (!auxBridge.url) {
        throw new Error("antigravity: auxiliary MCP bridge failed to expose a URL.");
      }

      const opened = await this.#openIsolatedSession({
        modelId: params.modelId,
        effort: params.effort,
        mcpServers: [buildBridgeMcpServer(auxServerName, auxBridge.url, auxToken)],
        systemPromptAppend,
        env: params.env,
        signal,
        effectiveTimeoutMs,
        isAux: true,
      });
      if (signal.aborted) {
        await opened.client.dispose(50).catch(() => {});
        throw makeAbortError("Antigravity turn aborted.");
      }
      activeClient = opened.client;
      sessionId = opened.sessionId;
      remainingWatchdogMs = opened.remainingWatchdogMs;
      envFingerprint = opened.envFingerprint;
      auxServerCount = opened.auxServerCount;
    } catch (err) {
      await auxBridge.close().catch(() => {});
      throw err;
    }

    let completedCleanly = false;
    let cleanupPromise: Promise<void> | undefined;
    const guard = createTurnGuard(params.signal, () => {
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
        await this.#releaseIsolatedClient({
          client: activeClient,
          envFingerprint,
          auxServerCount,
          isAux: true,
          reusable:
            completedCleanly && !signal.aborted && !isTimedOut() && !promptAbort.signal.aborted,
          disposeGraceMs,
        });
        await auxBridge.close().catch(() => {});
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
    auxBridge.setOnCallCancelled((callId) => {
      controller.dropBridgeCall(callId);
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

    void runWatchedPromptTurn({
      client: activeClient,
      sessionId,
      outboundPrompt: params.prompt,
      guard,
      onToolActivity: (activity) => {
        if (isBridgedMcpTool(activity, auxServerName)) {
          quotaTracker.noteToolActivity();
        }
      },
      onCompleted: () => {
        completedCleanly = true;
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
}
