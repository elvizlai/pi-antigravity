import { randomUUID } from "node:crypto";
import type { Api, Model } from "@earendil-works/pi-ai";
import type {
  ExtensionAPI,
  ExtensionContext,
  ProviderModelConfig,
} from "@earendil-works/pi-coding-agent";
import { Text } from "@earendil-works/pi-tui";
import { Type } from "typebox";
import { type AgyAuthStatus, checkAgyAuthStatus, checkAgyBinary } from "./src/acp/binary.ts";
import {
  getFallbackModels,
  mergeModelLists,
  modelCacheIsFresh,
  modelsFromCachedEntries,
  probeAgyModels,
} from "./src/acp/models.ts";
import { isAbortError } from "./src/acp/shared.ts";
import {
  type AgyUsageReport,
  computeUsageErrorBackoffMs,
  fetchAgyUsage,
  formatAgyUsageShort,
} from "./src/acp/usage.ts";
import { hasHostHindsightTools, sweepDeadPiToolsAgents } from "./src/bridge/agent-files.ts";
import { AgyPiBridge, selectBridgedTools } from "./src/bridge/server.ts";
import {
  ACTIVATE_SKILL_TOOL_NAME,
  activateSkillDescription,
  activateSkillParameters,
  handleActivateSkill,
  piPrivateSkills,
  type SkillLite,
} from "./src/bridge/skills.ts";
import { loadReadToolMedia, probeOversizedReadMedia } from "./src/provider/media.ts";
import {
  BRIDGE_PENDING_TOOL_MESSAGE,
  WRAPPER_TOOL_DESCRIPTION,
  WRAPPER_TOOL_NAME,
} from "./src/provider/prompt.ts";
import {
  formatAgyCall,
  formatAgyDoctorReport,
  isStaleExtensionContextError,
  openAgyUsagePicker,
  summarizeAgyResult,
  wrapperToolActiveAfterModelSwitch,
} from "./src/provider/render.ts";
import { AgyRuntime, type AgyRuntimeDeps } from "./src/provider/runtime.ts";
import {
  type AgyExecutionMode,
  type AgyToolMode,
  formatAgyFooterStatus,
  formatAgyToolModeStatus,
  loadAgySettings,
  parseAgyPlanArg,
  parseAgyToolModeFlag,
  resolveAgyExecutionMode,
  resolveAgyToolMode,
  saveAgySettings,
} from "./src/provider/settings.ts";
import {
  AGY_STATE_ENTRY_TYPE,
  type AgyConversationState,
  type AgyForkSource,
  type AgyPersistedState,
  parseAgyStateEntry,
  resolveForkableParentAgyConversation,
} from "./src/provider/state.ts";
import { createAntigravityStreamSimple } from "./src/provider/stream.ts";
import { AgyReplayStore } from "./src/provider/turn.ts";

const PROVIDER_ID = "antigravity";

function toProviderModelConfigs(models: readonly Model<string>[]): ProviderModelConfig[] {
  return models.map((m) => ({
    id: m.id,
    name: m.name,
    api: m.api as Api,
    baseUrl: m.baseUrl,
    reasoning: m.reasoning,
    ...(m.thinkingLevelMap ? { thinkingLevelMap: { ...m.thinkingLevelMap } } : {}),
    input: [...m.input],
    ...(m.inputLimits ? { inputLimits: m.inputLimits } : {}),
    cost: m.cost,
    contextWindow: m.contextWindow,
    maxTokens: m.maxTokens,
    ...(m.label ? { label: m.label } : {}),
    ...(m.rank !== undefined ? { rank: m.rank } : {}),
  }));
}

function parseExtraDirs(raw: unknown): string[] {
  if (typeof raw !== "string") return [];
  return raw
    .split(",")
    .map((entry) => entry.trim())
    .filter(Boolean);
}

export interface AntigravityExtensionDeps {
  fetchUsage?: typeof fetchAgyUsage;
  probeModels?: typeof probeAgyModels;
  checkAuthStatus?: typeof checkAgyAuthStatus;
  createRuntime?: (deps: AgyRuntimeDeps) => AgyRuntime;
}

export function createAntigravityExtension(
  deps: AntigravityExtensionDeps = {},
): (pi: ExtensionAPI) => void {
  const fetchUsage = deps.fetchUsage ?? fetchAgyUsage;
  const probeModels = deps.probeModels ?? probeAgyModels;
  const checkAuthStatus = deps.checkAuthStatus ?? checkAgyAuthStatus;
  const buildRuntime = deps.createRuntime ?? ((runtimeDeps) => new AgyRuntime(runtimeDeps));

  return function antigravityExtension(pi: ExtensionAPI): void {
    pi.registerFlag("agy-tools", {
      type: "string",
      description: "Antigravity tool routing at startup (pi | agy)",
    });
    pi.registerFlag("agy-plan", {
      type: "boolean",
      description: "Run Antigravity ACP sessions in plan execution mode",
      default: false,
    });
    pi.registerFlag("agy-sandbox", {
      type: "boolean",
      description: "Run agy acp with --sandbox",
      default: false,
    });
    pi.registerFlag("agy-add-dir", {
      type: "string",
      description: "Comma-separated extra directories passed via agy --add-dir",
    });

    const savedSettings = loadAgySettings();
    let defaultToolMode: AgyToolMode = resolveAgyToolMode(savedSettings.toolMode);
    let toolMode = defaultToolMode;
    let executionMode: AgyExecutionMode = "default";
    let sandbox = false;
    let extraDirs: string[] = [];
    let cliFlagsApplied = false;

    const applyCliFlagsOnce = () => {
      if (cliFlagsApplied) return;
      cliFlagsApplied = true;
      const flagToolMode = parseAgyToolModeFlag(pi.getFlag("agy-tools"));
      if (flagToolMode) {
        defaultToolMode = flagToolMode;
        toolMode = flagToolMode;
      }
      if (pi.getFlag("agy-plan") === true) {
        executionMode = "plan";
      }
      sandbox = Boolean(pi.getFlag("agy-sandbox"));
      extraDirs = parseExtraDirs(pi.getFlag("agy-add-dir"));
    };

    let lifecycleAbort = new AbortController();
    const isShutdown = () => lifecycleAbort.signal.aborted;
    const pendingDisposals = new Set<Promise<void>>();
    const trackDispose = (target: AgyRuntime | undefined): Promise<void> => {
      if (!target) return Promise.resolve();
      const task = target
        .dispose()
        .catch(() => {})
        .finally(() => {
          pendingDisposals.delete(task);
        });
      pendingDisposals.add(task);
      return task;
    };

    const bridgeToken = randomUUID();
    const bridgeServerName = `pi-${randomUUID().replaceAll("-", "").slice(0, 12)}`;
    const bridge = new AgyPiBridge(bridgeServerName);
    bridge.requireToken(bridgeToken);
    bridge.setToolSource(() =>
      isShutdown() ? [] : selectBridgedTools(pi.getAllTools(), pi.getActiveTools(), toolMode),
    );

    const USAGE_SUMMARY_TTL_MS = 5 * 60_000;
    const USAGE_ERROR_BACKOFF_MS = 60_000;
    const USAGE_MAX_ERROR_BACKOFF_MS = 15 * 60_000;

    const replayStore = new AgyReplayStore();
    let activeCtx: ExtensionContext | undefined;
    let pendingState: AgyConversationState | undefined;
    let pendingCloneFork: { piSessionId: string; source: AgyForkSource } | undefined;
    let runtime: AgyRuntime | undefined;
    let usageReport: AgyUsageReport | undefined;
    let usageRequest: { signal: AbortSignal } | undefined;
    let nextUsageFetchAt = 0;
    let usageFailureCount = 0;
    let privateSkills: SkillLite[] = [];
    let bridgeStartPromise: Promise<boolean> | undefined;

    const notify = (
      ctx: ExtensionContext | undefined,
      message: string,
      level: "info" | "warning" | "error" = "info",
    ) => {
      if (isShutdown() || !ctx) return;
      try {
        if (ctx.hasUI) ctx.ui.notify(message, level);
      } catch (error) {
        if (!isStaleExtensionContextError(error)) throw error;
      }
    };

    const setWorkingMessage = (ctx: ExtensionContext | undefined, message: string | undefined) => {
      if (isShutdown() || !ctx) return;
      try {
        if (ctx.hasUI) ctx.ui.setWorkingMessage(message);
      } catch (error) {
        if (!isStaleExtensionContextError(error)) throw error;
      }
    };

    const ensureBridgeStarted = async (warn?: (message: string) => void): Promise<boolean> => {
      if (isShutdown()) return false;
      // start() creates the server before listen() has assigned its port.
      if (bridge.running && !bridgeStartPromise) return true;
      bridgeStartPromise ??= bridge
        .start()
        .then(() => {
          if (isShutdown()) return false;
          bridge.refreshTools();
          return true;
        })
        .catch((error) => {
          if (!isShutdown() && !isStaleExtensionContextError(error)) {
            const message = error instanceof Error ? error.message : String(error);
            warn?.(`antigravity: pi-tool bridge unavailable (${message}).`);
          }
          return false;
        })
        .finally(() => {
          bridgeStartPromise = undefined;
        });
      const started = await bridgeStartPromise;
      if (isShutdown()) {
        await bridge.close();
        return false;
      }
      return started;
    };

    const stopBridge = async () => {
      await bridgeStartPromise?.catch(() => {});
      await bridge.close();
    };

    const updateStatus = (ctx: ExtensionContext | undefined) => {
      if (isShutdown() || !ctx) return;
      try {
        if (!ctx.hasUI) return;
        if (ctx.model?.provider !== PROVIDER_ID) {
          ctx.ui.setStatus(PROVIDER_ID, undefined);
          return;
        }
        const quotaSummary = usageReport
          ? formatAgyUsageShort(usageReport, ctx.model.id, new Date(), (level, text) =>
              ctx.ui.theme.fg(level, text),
            )
          : "";
        ctx.ui.setStatus(PROVIDER_ID, formatAgyFooterStatus(toolMode, executionMode, quotaSummary));
      } catch (error) {
        if (!isStaleExtensionContextError(error)) throw error;
      }
    };

    // A manual refresh supersedes background work. Only the latest live request
    // may update the footer or its retry deadline.
    const loadUsage = async (signal = lifecycleAbort.signal) => {
      const request = { signal };
      usageRequest = request;
      try {
        const report = await fetchUsage({ signal });
        if (!signal.aborted && usageRequest === request) {
          usageReport = report;
          usageFailureCount = 0;
          nextUsageFetchAt = Date.now() + USAGE_SUMMARY_TTL_MS;
          updateStatus(activeCtx);
        }
        return report;
      } catch (error) {
        if (!signal.aborted && usageRequest === request) {
          nextUsageFetchAt =
            Date.now() +
            computeUsageErrorBackoffMs(
              ++usageFailureCount,
              USAGE_ERROR_BACKOFF_MS,
              USAGE_MAX_ERROR_BACKOFF_MS,
            );
        }
        throw error;
      } finally {
        if (usageRequest === request) usageRequest = undefined;
      }
    };

    const refreshUsageSummary = (ctx: ExtensionContext | undefined, force = false) => {
      if (isShutdown() || (usageRequest && !usageRequest.signal.aborted)) return;
      if (!force && Date.now() < nextUsageFetchAt) return;
      try {
        if (ctx?.hasUI && ctx.model?.provider === PROVIDER_ID) void loadUsage().catch(() => {});
      } catch (error) {
        if (!isStaleExtensionContextError(error)) throw error;
      }
    };

    const syncWrapperTool = (ctx: ExtensionContext) => {
      const next = wrapperToolActiveAfterModelSwitch(
        pi.getActiveTools(),
        WRAPPER_TOOL_NAME,
        ctx.model?.provider,
        PROVIDER_ID,
      );
      if (next) {
        pi.setActiveTools([...next]);
      }
    };

    const applyPrivateSkills = (skills: readonly SkillLite[], cwd: string) => {
      privateSkills = piPrivateSkills([...skills], cwd);
      if (privateSkills.length === 0) {
        bridge.setDynamicTools([]);
        return;
      }
      bridge.setDynamicTools([
        {
          name: ACTIVATE_SKILL_TOOL_NAME,
          description: activateSkillDescription(privateSkills),
          parameters: activateSkillParameters(privateSkills),
          handler: (args) => handleActivateSkill(privateSkills, args),
        },
      ]);
    };

    const createRuntimeForCwd = (cwd: string): AgyRuntime =>
      buildRuntime({
        cwd,
        bridge,
        bridgeToken,
        toolMode,
        getExecutionMode: () => executionMode,
        isHostHindsightActive: () =>
          isShutdown() ? false : hasHostHindsightTools(pi.getAllTools()),
        isWrapperToolActive: () =>
          isShutdown() ? false : pi.getActiveTools().includes(WRAPPER_TOOL_NAME),
        sandbox,
        extraDirs,
        firstResponseTimeoutMs: savedSettings.firstResponseTimeoutMs,
        ensureBridge: () => ensureBridgeStarted((msg) => notify(activeCtx, msg, "warning")),
        onPersistedState: (state) => {
          pendingState = state;
          pendingCloneFork = undefined;
        },
        onWorkingStatus: (message) => setWorkingMessage(activeCtx, message),
      });

    const getRuntime = (): AgyRuntime => {
      applyCliFlagsOnce();
      const cwd = (!isShutdown() ? activeCtx?.cwd : undefined) ?? process.cwd();
      if (!runtime) {
        runtime = createRuntimeForCwd(cwd);
      }
      return runtime;
    };

    const cachedModels = savedSettings.cachedModels
      ? modelsFromCachedEntries(savedSettings.cachedModels)
      : [];
    let currentModels =
      cachedModels.length > 0
        ? mergeModelLists(cachedModels, getFallbackModels())
        : getFallbackModels();
    let modelsFetchedAt = cachedModels.length ? savedSettings.modelsFetchedAt : undefined;

    pi.registerProvider(PROVIDER_ID, {
      name: "Antigravity (ACP)",
      api: "antigravity-acp",
      baseUrl: "acp://agy",
      apiKey: "antigravity-acp-local",
      models: toProviderModelConfigs(currentModels),
      refreshModels: async (context) => {
        if (context.signal.aborted || (!context.allowNetwork && !context.force)) {
          return toProviderModelConfigs(currentModels);
        }
        if (!context.force && modelCacheIsFresh({ fetchedAt: modelsFetchedAt })) {
          return toProviderModelConfigs(currentModels);
        }
        const probed = context.force
          ? await probeModels({ signal: context.signal })
          : await probeModels({ signal: context.signal, timeoutMs: 5_000 }).catch(() => []);
        if (context.signal.aborted) return toProviderModelConfigs(currentModels);
        if (probed.length > 0) {
          currentModels = mergeModelLists(probed, getFallbackModels());
          modelsFetchedAt = Date.now();
          saveAgySettings({
            cachedModels: currentModels.map((m) => ({
              id: m.id,
              name: m.name,
              ...(m.thinkingLevelMap ? { thinkingLevelMap: m.thinkingLevelMap } : {}),
            })),
            modelsFetchedAt,
          });
        } else if (context.force) {
          throw new Error("`agy models` returned no models.");
        }
        return toProviderModelConfigs(currentModels);
      },
      streamSimple: createAntigravityStreamSimple({
        getRuntime,
        appendUsage: (model, usage) => {
          if (isShutdown() || !activeCtx) return;
          try {
            pi.appendUsage({ kind: "acp-internal", provider: PROVIDER_ID, model, usage });
          } catch (error) {
            // A failed stats write must not turn a completed prompt into a retry.
            notify(activeCtx, `Could not record Antigravity usage: ${error}`, "warning");
          }
        },
        getSessionId: () =>
          (!isShutdown() ? activeCtx?.sessionManager.getSessionId() : undefined) ?? "default",
        getBranchEntries: () =>
          (!isShutdown() ? activeCtx?.sessionManager.getBranch() : undefined) ?? [],
        getAllEntries: () =>
          (!isShutdown() ? activeCtx?.sessionManager.getEntries() : undefined) ?? [],
        getPendingForkSource: () =>
          !isShutdown() &&
          activeCtx &&
          pendingCloneFork?.piSessionId === activeCtx.sessionManager.getSessionId()
            ? pendingCloneFork.source
            : undefined,
        requireMatchingSessionId: () => !isShutdown() && activeCtx !== undefined,
        getExecutionMode: () => executionMode,
        getMainToolNames: () => (isShutdown() ? [] : pi.getAllTools().map((t) => t.name)),
        replayStore,
      }),
    });

    pi.registerTool({
      name: WRAPPER_TOOL_NAME,
      label: WRAPPER_TOOL_NAME,
      description: WRAPPER_TOOL_DESCRIPTION,
      exposure: "model-only",
      defaultActive: false,
      parameters: Type.Object({
        tool: Type.String(),
        kind: Type.Optional(Type.String()),
        locations: Type.Optional(
          Type.Array(
            Type.Object({
              path: Type.String(),
              line: Type.Optional(Type.Number()),
            }),
          ),
        ),
        input: Type.Record(Type.String(), Type.Unknown()),
      }),
      async execute(toolCallId, params) {
        const recorded = replayStore.take(toolCallId);
        if (!recorded) {
          return {
            content: [{ type: "text", text: BRIDGE_PENDING_TOOL_MESSAGE }],
            details: {
              title: params.tool,
              ...(params.kind ? { kind: params.kind } : {}),
            },
          };
        }
        const text = recorded.error ?? recorded.output ?? "";
        return {
          content: [{ type: "text", text }],
          details: {
            title: recorded.title,
            ...(recorded.kind ? { kind: recorded.kind } : {}),
            ...(recorded.durationSeconds !== undefined
              ? { durationSeconds: recorded.durationSeconds }
              : {}),
          },
          ...(recorded.error ? { isError: true } : {}),
        };
      },
      renderCall(args, theme) {
        return new Text(
          formatAgyCall(
            {
              tool: args.tool,
              kind: args.kind,
              locations: args.locations,
              input: args.input,
            },
            theme,
          ),
          0,
          0,
        );
      },
      renderResult(result, options, theme) {
        const details = result.details as
          | { title?: string; kind?: string; durationSeconds?: number }
          | undefined;
        const rawText = result.content
          .filter((item): item is { type: "text"; text: string } => item.type === "text")
          .map((item) => item.text)
          .join("\n")
          .trim();

        if (result.isError) {
          const line = rawText.split("\n", 1)[0] ?? "tool error";
          return new Text(theme.fg("error", line), 0, 0);
        }

        const summary = summarizeAgyResult(details?.kind, rawText);
        const meta: string[] = [];
        if (summary.counts) meta.push(summary.counts);
        if (details?.durationSeconds !== undefined) {
          meta.push(`${details.durationSeconds.toFixed(1)}s`);
        }

        if (!options.expanded) {
          const preview = meta.length > 0 ? meta.join(" · ") : (rawText.split("\n", 1)[0] ?? "");
          return new Text(preview ? theme.fg("toolOutput", preview) : "", 0, 0);
        }
        const header = meta.length > 0 ? `${theme.fg("muted", meta.join(" · "))}\n` : "";
        return new Text(`${header}${theme.fg("toolOutput", rawText)}`, 0, 0);
      },
    });

    pi.registerEntryRenderer<AgyPersistedState>(AGY_STATE_ENTRY_TYPE, (entry, _options, theme) => {
      const parsed = parseAgyStateEntry(entry.data);
      if (parsed?.kind !== "reset") return undefined;
      return new Text(theme.fg("muted", "antigravity conversation reset"), 0, 0);
    });

    pi.registerCommand("agy-tools", {
      description: "Show tool routing or choose pi | agy before the first message",
      getArgumentCompletions(prefix) {
        const items = ["pi", "agy"]
          .filter((value) => value.startsWith(prefix.trim().toLowerCase()))
          .map((value) => ({ value, label: value }));
        return items.length ? items : null;
      },
      async handler(args, ctx) {
        applyCliFlagsOnce();
        const arg = args.trim().toLowerCase();
        const next = parseAgyToolModeFlag(arg);
        if (!arg || arg === "status" || next === toolMode) {
          notify(ctx, `Antigravity tool mode: ${formatAgyToolModeStatus(toolMode)}`);
          return;
        }
        if (!next) {
          notify(ctx, "Usage: /agy-tools [pi|agy]", "warning");
          return;
        }
        // Check all branches: /tree can rewind the current branch to an empty root.
        if (
          !ctx.isIdle() ||
          ctx.sessionManager.getEntries().some((entry) => entry.type === "message")
        ) {
          notify(
            ctx,
            "Tool mode is locked for this session. Use /new to choose another mode.",
            "warning",
          );
          return;
        }

        const signal = lifecycleAbort.signal;
        const previous = runtime;
        runtime = undefined;
        pendingCloneFork = undefined;
        toolMode = next;
        bridge.refreshTools();
        updateStatus(ctx);
        await trackDispose(previous);
        if (signal.aborted || toolMode !== next) return;
        if (next === "native") await stopBridge();
        if (signal.aborted || toolMode !== next) return;
        triggerBackgroundWarmup(ctx);
        notify(ctx, `Antigravity tool mode: ${formatAgyToolModeStatus(next)} (this session only)`);
      },
    });

    pi.registerCommand("agy-plan", {
      description: "Toggle Antigravity plan execution mode (on | off)",
      getArgumentCompletions(prefix) {
        const query = prefix.trim().toLowerCase();
        const items = [
          { value: "on", label: "on", description: "Enable ACP plan mode" },
          { value: "off", label: "off", description: "Use default ACP execution mode" },
        ].filter((item) => item.value.startsWith(query));
        return items.length > 0 ? items : null;
      },
      async handler(args, ctx) {
        applyCliFlagsOnce();
        const action = parseAgyPlanArg(args);
        if (action.kind === "status") {
          executionMode = executionMode === "plan" ? "default" : "plan";
        } else if (action.kind === "set") {
          executionMode = resolveAgyExecutionMode(action.enabled);
        } else {
          notify(ctx, `Invalid argument "${action.raw}". Use: on | off`, "warning");
          return;
        }
        updateStatus(ctx);
        notify(ctx, `Antigravity execution mode: ${executionMode}`);
      },
    });

    pi.registerCommand("agy-reset", {
      description: "Reset the active Antigravity ACP conversation",
      async handler(_args, ctx) {
        const signal = lifecycleAbort.signal;
        if (!ctx.isIdle()) {
          notify(
            ctx,
            "Wait for Pi to finish before resetting the Antigravity conversation.",
            "warning",
          );
          return;
        }
        await runtime?.resetConversation();
        if (signal.aborted) return;
        pendingState = undefined;
        pendingCloneFork = undefined;
        pi.appendEntry(AGY_STATE_ENTRY_TYPE, {
          version: 1,
          kind: "reset",
          sessionId: ctx.sessionManager.getSessionId(),
          cwd: ctx.cwd,
        });
        updateStatus(ctx);
        notify(ctx, "Antigravity conversation reset; a new ACP session starts on the next prompt.");
      },
    });

    pi.registerCommand("agy-doctor", {
      description:
        "Verify agy CLI version, auth status, ACP transport, bridge state, and quota status",
      async handler(_args, ctx) {
        const signal = lifecycleAbort.signal;
        applyCliFlagsOnce();
        let binary: string | undefined;
        let version: string | undefined;
        let binaryError: string | undefined;
        try {
          const info = await checkAgyBinary({ signal });
          binary = info.binary;
          version = info.version;
        } catch (err) {
          if (signal.aborted || isAbortError(err)) return;
          binaryError = err instanceof Error ? err.message : String(err);
        }
        if (signal.aborted) return;

        let authStatus: AgyAuthStatus | undefined;
        if (!binaryError && binary) {
          try {
            authStatus = await checkAuthStatus({ binary, signal });
          } catch (err) {
            if (signal.aborted || isAbortError(err)) return;
            authStatus = {
              signedIn: false,
              summary: err instanceof Error ? err.message : String(err),
            };
          }
        }
        if (signal.aborted) return;

        const bridgedCount = selectBridgedTools(
          pi.getAllTools(),
          pi.getActiveTools(),
          toolMode,
        ).length;
        const report = formatAgyDoctorReport({
          binary,
          version,
          binaryError,
          authStatus,
          toolMode: formatAgyToolModeStatus(toolMode),
          executionMode,
          conversationId: runtime?.conversationId,
          bridgeStatus: bridge.running ? `running (${bridge.serverName})` : "idle",
          acpConnected: runtime?.isConnected ?? false,
          bridgedToolCount: bridgedCount,
          quotaError: runtime?.lastQuotaError,
        });
        notify(
          ctx,
          report,
          binaryError ? "error" : authStatus?.signedIn === false ? "warning" : "info",
        );
      },
    });

    pi.registerCommand("agy-models", {
      description: "Refresh available Antigravity ACP models from agy CLI",
      async handler(_args, ctx) {
        const signal = lifecycleAbort.signal;
        if (signal.aborted) return;
        const result = await ctx.modelRegistry.refresh({ providers: [PROVIDER_ID], force: true });
        if (signal.aborted) return;
        const err = result.errors.get(PROVIDER_ID);
        if (err) {
          notify(ctx, `Failed to refresh Antigravity models: ${err.message}`, "error");
          return;
        }
        const ids = currentModels.map((m) => m.id);
        const selected = ctx.model;
        const missing = selected?.provider === PROVIDER_ID && !ids.includes(selected.id);
        notify(
          ctx,
          `Antigravity models (${ids.length}): ${ids.join(", ")}` +
            (missing
              ? `\n${selected.id} is no longer listed. Choose another model with /model.`
              : ""),
          missing ? "warning" : "info",
        );
      },
    });

    pi.registerCommand("agy-usage", {
      description: "Show Antigravity model quotas (5-hour and weekly limits)",
      async handler(args, ctx) {
        if (args.trim()) {
          notify(ctx, "Usage: /agy-usage", "warning");
          return;
        }
        await openAgyUsagePicker(ctx, loadUsage, lifecycleAbort.signal);
      },
    });

    const triggerBackgroundWarmup = (ctx: ExtensionContext) => {
      const signal = lifecycleAbort.signal;
      if (signal.aborted) return;
      try {
        if (!ctx.hasUI || ctx.model?.provider !== PROVIDER_ID) return;
      } catch (error) {
        if (isStaleExtensionContextError(error)) return;
        throw error;
      }
      const mode = toolMode;
      void (async () => {
        // Yield a microtask so other extensions' synchronous session_start hooks
        // (e.g. Hindsight) finish registering tools before warmupClient reads them.
        await Promise.resolve();
        if (signal.aborted || mode !== toolMode || activeCtx?.model?.provider !== PROVIDER_ID)
          return;
        // Let the runtime own bridge startup so switching away can cancel warmup.
        await getRuntime().warmupClient({ signal });
      })().catch(() => {});
    };

    pi.on("session_start", async (event, ctx) => {
      applyCliFlagsOnce();
      toolMode = defaultToolMode;
      if (lifecycleAbort.signal.aborted) {
        lifecycleAbort = new AbortController();
      }
      const signal = lifecycleAbort.signal;
      activeCtx = ctx;
      pendingState = undefined;
      pendingCloneFork = undefined;
      void sweepDeadPiToolsAgents();
      if (runtime) {
        const prev = runtime;
        runtime = undefined;
        await trackDispose(prev);
        if (signal.aborted) return;
      }
      syncWrapperTool(ctx);
      bridge.refreshTools();
      updateStatus(ctx);
      if (ctx.model?.provider === PROVIDER_ID) {
        refreshUsageSummary(ctx);
        if (event.reason === "fork") {
          const piSessionId = ctx.sessionManager.getSessionId();
          const source = await resolveForkableParentAgyConversation({
            sessionId: piSessionId,
            cwd: ctx.cwd,
            branchEntries: ctx.sessionManager.getBranch(),
            previousSessionFile: event.previousSessionFile,
            signal,
          });
          if (signal.aborted) return;
          if (source) {
            pendingCloneFork = { piSessionId, source };
          }
        }
        triggerBackgroundWarmup(ctx);
      }
    });

    pi.on("model_select", (_event, ctx) => {
      if (isShutdown()) return;
      activeCtx = ctx;
      syncWrapperTool(ctx);
      updateStatus(ctx);
      if (ctx.model?.provider === PROVIDER_ID) {
        refreshUsageSummary(ctx);
        triggerBackgroundWarmup(ctx);
      } else {
        const prev = runtime;
        runtime = undefined;
        void trackDispose(prev);
        // Keep MCP available for the retiring clients' DELETE requests. A quick
        // switch back may already be using the same bridge when they finish.
        void Promise.all([...pendingDisposals, bridgeStartPromise]).then(() => {
          if (!runtime && activeCtx && activeCtx.model?.provider !== PROVIDER_ID)
            return bridge.close();
        });
      }
    });

    pi.on("session_tree", async (_event, ctx) => {
      const signal = lifecycleAbort.signal;
      activeCtx = ctx;
      pendingState = undefined;
      pendingCloneFork = undefined;
      await runtime?.invalidateConversation();
      if (signal.aborted) return;
      syncWrapperTool(ctx);
      updateStatus(ctx);
    });

    pi.on("session_compact", async (_event, ctx) => {
      const signal = lifecycleAbort.signal;
      activeCtx = ctx;
      pendingState = undefined;
      pendingCloneFork = undefined;
      await runtime?.invalidateConversation();
      if (signal.aborted) return;
      updateStatus(ctx);
    });

    pi.on("before_agent_start", async (event, ctx) => {
      applyCliFlagsOnce();
      activeCtx = ctx;
      applyPrivateSkills(
        event.systemPromptOptions.skills.filter((skill) => !skill.disableModelInvocation),
        ctx.cwd,
      );
      if (ctx.model?.provider !== PROVIDER_ID) {
        pendingCloneFork = undefined;
        return;
      }
      if (toolMode === "pi") await ensureBridgeStarted();
    });

    pi.on("tool_call", async (event, ctx) => {
      if (
        isShutdown() ||
        toolMode !== "pi" ||
        ctx.model?.provider !== PROVIDER_ID ||
        !ctx.model.input.includes("image") ||
        event.toolName !== "read" ||
        event.parentToolCallId !== undefined ||
        event.input.offset !== undefined ||
        event.input.limit !== undefined ||
        !runtime?.hasPendingBridgeCall(event.toolCallId)
      ) {
        return undefined;
      }
      const rawPath = event.input.path;
      if (typeof rawPath !== "string" || !rawPath.trim()) {
        return undefined;
      }
      const oversizedSummary = await probeOversizedReadMedia(rawPath, ctx.cwd);
      if (!oversizedSummary) {
        return undefined;
      }
      return { block: true, reason: oversizedSummary };
    });

    pi.on("tool_result", async (event, ctx) => {
      if (
        isShutdown() ||
        toolMode !== "pi" ||
        ctx.model?.provider !== PROVIDER_ID ||
        !ctx.model.input.includes("image") ||
        event.toolName !== "read" ||
        event.isError ||
        event.parentToolCallId !== undefined ||
        event.input.offset !== undefined ||
        event.input.limit !== undefined ||
        event.content.some((block) => block.type === "image") ||
        !runtime?.hasPendingBridgeCall(event.toolCallId)
      ) {
        return undefined;
      }
      const rawPath = event.input.path;
      if (typeof rawPath !== "string" || !rawPath.trim()) {
        return undefined;
      }
      const firstText = event.content.find((block) => block.type === "text")?.text;
      const loaded = await loadReadToolMedia(rawPath, ctx.cwd, { firstText });
      if (!loaded) {
        return undefined;
      }
      if (loaded.status === "oversized") {
        return {
          content: [{ type: "text", text: loaded.summary }],
          details: {},
        };
      }
      if (!runtime?.stageToolMedia(event.toolCallId, loaded.item)) {
        return undefined;
      }
      return {
        content: [{ type: "text", text: loaded.summary }],
        details: {},
      };
    });

    pi.on("agent_end", async () => {
      setWorkingMessage(activeCtx, undefined);
      const signal = lifecycleAbort.signal;
      await runtime?.settleAfterAgentEnd();
      if (signal.aborted) {
        pendingState = undefined;
        replayStore.clear();
        return;
      }
      if (pendingState) {
        pi.appendEntry(AGY_STATE_ENTRY_TYPE, pendingState);
        pendingState = undefined;
      }
      replayStore.clear();
    });

    pi.on("agent_settled", () => {
      refreshUsageSummary(activeCtx, Boolean(runtime?.lastQuotaError));
    });

    pi.on("session_shutdown", async () => {
      lifecycleAbort.abort();
      activeCtx = undefined;
      pendingState = undefined;
      pendingCloneFork = undefined;
      const currentRuntime = runtime;
      runtime = undefined;
      bridge.cancelPendingCalls(
        "antigravity: pi session shut down while the tool call was pending.",
      );
      try {
        await Promise.all([trackDispose(currentRuntime), ...pendingDisposals]);
      } finally {
        await stopBridge();
      }
    });
  };
}

export default function antigravityExtension(pi: ExtensionAPI): void {
  createAntigravityExtension()(pi);
}
