import { randomUUID } from "node:crypto";
import type { TranscriptContext } from "@earendil-works/pi-ai";
import { checkAgyBinary } from "../acp/binary.ts";
import { type AcpHttpMcpServer, AgyAcpClient, type AgyAcpClientOptions } from "../acp/client.ts";
import { isBridgedMcpTool } from "../acp/events.ts";
import {
  auxToolsSystemPrompt,
  resolveAgyChildEnv,
  TOOLLESS_SYSTEM_PROMPT,
} from "../bridge/agent-files.ts";
import { AgyPiBridge } from "../bridge/server.ts";
import { collectTurnToolResults } from "./prompt.ts";
import {
  type AgyAcpClientLike,
  type AgyRuntimeDeps,
  buildBridgeMcpServer,
  composeSystemPromptAppend,
  computeEffectiveTimeoutMs,
  createSetupDeadline,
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
import { createTurnGuard, runWatchedPromptTurn } from "./turn-runner.ts";

interface IsolatedTurn {
  handle: TurnSessionHandle;
  bridge?: AgyPiBridge;
  stop: () => Promise<void>;
}

interface IsolatedWorker {
  client: AgyAcpClientLike;
  envFingerprint: string;
  auxServerCount: number;
}

/** Ephemeral and auxiliary requests lease one worker each. Only auxiliary turns
 * have an MCP bridge. Both may return a clean worker to the single idle slot. */
export class IsolatedTurnManager {
  readonly #deps: AgyRuntimeDeps;
  readonly #ensureToollessAgent: () => Promise<string>;
  #idle?: IsolatedWorker & { timer: ReturnType<typeof setTimeout> };
  #active = new Set<IsolatedTurn>();
  #lifetime = new AbortController();

  constructor(options: { deps: AgyRuntimeDeps; ensureToollessAgent: () => Promise<string> }) {
    this.#deps = options.deps;
    this.#ensureToollessAgent = options.ensureToollessAgent;
  }

  /** Release both parked and leased workers, including toolless requests. */
  async dispose(): Promise<void> {
    this.#lifetime.abort();
    this.#lifetime = new AbortController();
    const idle = this.#idle;
    this.#idle = undefined;
    if (idle) clearTimeout(idle.timer);
    const stops = [...this.#active].map((turn) => turn.stop());
    if (idle) stops.push(idle.client.dispose().catch(() => {}));
    await Promise.all(stops);
  }

  async #acquireWorker(
    env: Record<string, string> | undefined,
    signal: AbortSignal,
  ): Promise<IsolatedWorker> {
    const effectiveEnv = resolveAgyChildEnv({
      hostHindsightActive: this.#deps.isHostHindsightActive?.(),
      env,
    });
    const envFingerprint = stableEnvFingerprint(effectiveEnv);
    const idle = this.#idle;
    if (idle?.client.isAlive && idle.envFingerprint === envFingerprint) {
      this.#idle = undefined;
      clearTimeout(idle.timer);
      return idle;
    }

    const [agentName, verified] = await Promise.all([
      this.#ensureToollessAgent(),
      this.#deps.checkBinary
        ? this.#deps.checkBinary(this.#deps.binaryPath, signal)
        : checkAgyBinary({ binaryPath: this.#deps.binaryPath, signal }),
    ]);
    signal.throwIfAborted();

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
      await client.initialize({ signal });
      return { client, envFingerprint, auxServerCount: 0 };
    } catch (err) {
      await client.dispose(50).catch(() => {});
      throw err;
    }
  }

  async #releaseWorker(worker: IsolatedWorker, reusable: boolean): Promise<void> {
    const ttl = this.#deps.isolatedIdleTtlMs ?? DEFAULT_ISOLATED_IDLE_TTL_MS;
    if (
      !reusable ||
      !worker.client.isAlive ||
      ttl <= 0 ||
      this.#idle ||
      worker.auxServerCount >= MAX_ISOLATED_AUX_SERVERS
    ) {
      await worker.client.dispose(reusable ? 2_500 : 50).catch(() => {});
      return;
    }

    const timer = setTimeout(() => {
      if (this.#idle?.timer !== timer) return;
      this.#idle = undefined;
      void worker.client.dispose().catch(() => {});
    }, ttl);
    timer.unref();
    this.#idle = { ...worker, timer };
  }

  startEphemeralTurn(params: StartEphemeralTurnParams): Promise<TurnSessionHandle> {
    return this.#startTurn(params);
  }

  matchesAuxiliaryTurn(messages: TranscriptContext["messages"]): boolean {
    return this.#findMatchingAuxiliaryTurn(messages) !== undefined;
  }

  #findMatchingAuxiliaryTurn(messages: TranscriptContext["messages"]): IsolatedTurn | undefined {
    for (const turn of this.#active) {
      if (!turn.bridge?.pendingCount) continue;
      const pendingIds = new Set(turn.bridge.pendingCallIds);
      if (collectTurnToolResults(messages, pendingIds).length > 0) return turn;
    }
    return undefined;
  }

  async startOrContinueAuxiliaryTurn(params: StartAuxiliaryTurnParams): Promise<TurnSessionHandle> {
    const existing = this.#findMatchingAuxiliaryTurn(params.messages);
    if (!existing) return this.#startTurn(params, params.tools);
    resolveBridgeResultsFor(existing.bridge, params.messages, { allowImages: false });
    return existing.handle;
  }

  async #startTurn(
    params: StartEphemeralTurnParams,
    tools?: StartAuxiliaryTurnParams["tools"],
  ): Promise<TurnSessionHandle> {
    const lifetime = this.#lifetime.signal;
    const effectiveTimeoutMs = computeEffectiveTimeoutMs(
      params.timeoutMs,
      this.#deps.firstResponseTimeoutMs,
    );
    const deadline = createSetupDeadline(effectiveTimeoutMs, lifetime, params.signal);
    const { signal } = deadline;
    let bridge: AgyPiBridge | undefined;
    let worker: IsolatedWorker | undefined;
    try {
      signal.throwIfAborted();
      const mcpServers: AcpHttpMcpServer[] = [];
      if (tools) {
        const name = `pi-aux-${randomUUID().replaceAll("-", "").slice(0, 12)}`;
        const token = randomUUID();
        bridge = new AgyPiBridge(name, undefined, name);
        bridge.requireToken(token);
        bridge.setTools(tools);
        await bridge.start();
        signal.throwIfAborted();
        if (!bridge.url) {
          throw new Error("antigravity: auxiliary MCP bridge failed to expose a URL.");
        }
        mcpServers.push(buildBridgeMcpServer(name, bridge.url, token));
      }

      worker = await this.#acquireWorker(params.env, signal);
      signal.throwIfAborted();
      if (bridge) worker.auxServerCount++;
      const { sessionId, configOptions } = await worker.client.newSession({
        cwd: this.#deps.cwd,
        mcpServers,
        systemPromptAppend: composeSystemPromptAppend(
          bridge ? auxToolsSystemPrompt(bridge.serverName) : TOOLLESS_SYSTEM_PROMPT,
          params.systemPromptAppend,
        ),
        signal,
      });
      signal.throwIfAborted();
      await syncSessionConfigTo(
        worker.client,
        sessionId,
        { modelId: params.modelId, effort: params.effort, executionMode: "default" },
        configOptions,
        { signal },
      );
      signal.throwIfAborted();
      return this.#runTurn(
        params,
        worker,
        sessionId,
        bridge,
        lifetime,
        effectiveTimeoutMs,
        deadline.remainingMs(),
      );
    } catch (err) {
      const error = mapSessionSetupError(err, effectiveTimeoutMs, signal);
      if (worker) await worker.client.dispose(50).catch(() => {});
      await bridge?.close().catch(() => {});
      throw error;
    } finally {
      deadline.clear();
    }
  }

  #runTurn(
    params: StartEphemeralTurnParams,
    worker: IsolatedWorker,
    sessionId: string,
    bridge: AgyPiBridge | undefined,
    lifetime: AbortSignal,
    effectiveTimeoutMs: number,
    remainingWatchdogMs: number,
  ): TurnSessionHandle {
    const { client } = worker;
    const guard = createTurnGuard(params.signal, () => {
      bridge?.cancelPendingCalls(
        "antigravity: auxiliary turn aborted while tool call was pending.",
      );
    });
    const { controller, quotaTracker, promptAbort } = guard;
    const handle = { controller, signalTurnAbort: guard.requestAbort };

    // Shutdown, the watchdog and prompt completion can race. Release the lease once,
    // and never park a worker after its owning runtime was disposed.
    let completed = false;
    let cleanup: Promise<void> | undefined;
    const release = (force = false) => {
      cleanup ??= (async () => {
        guard.disarm();
        if (bridge?.cancelPendingCalls()) await bridge.flushResponses().catch(() => {});
        if (!force) await client.closeSession(sessionId, { signal: lifetime }).catch(() => {});
        await this.#releaseWorker(
          worker,
          completed && !lifetime.aborted && !promptAbort.signal.aborted,
        );
        await bridge?.close().catch(() => {});
        this.#active.delete(turn);
      })();
      return cleanup;
    };
    const turn: IsolatedTurn = {
      bridge,
      handle,
      stop: () => {
        guard.requestAbort();
        return release(true);
      },
    };
    this.#active.add(turn);

    bridge?.setOnCall((call) => {
      if (controller.isSettled || promptAbort.signal.aborted) return false;
      guard.noteFirstResponse();
      quotaTracker.noteToolActivity();
      controller.pushActivity({
        type: "bridge_call",
        callId: call.id,
        name: call.tool,
        args: call.args,
      });
      return true;
    });
    bridge?.setOnCallCancelled((callId) => controller.dropBridgeCall(callId));

    void runWatchedPromptTurn({
      client,
      sessionId,
      outboundPrompt: params.prompt,
      guard,
      effectiveTimeoutMs,
      remainingWatchdogMs,
      onTimeout: () => void release(true),
      onToolActivity: (activity) => {
        if (bridge && isBridgedMcpTool(activity, bridge.serverName)) {
          quotaTracker.noteToolActivity();
        }
      },
      onCompleted: () => {
        completed = true;
      },
      onFinally: release,
    });
    return handle;
  }
}
