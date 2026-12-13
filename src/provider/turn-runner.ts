import type { AcpContentBlock } from "../acp/client.ts";
import {
  type AgyActivity,
  type AgyToolView,
  acpUpdateToActivity,
  extractAcpConfigOptionUpdate,
  normalizeAcpPromptUsage,
} from "../acp/events.ts";
import type { AgyAcpConfigOption } from "../acp/models.ts";
import { AgyQuotaTurnTracker, formatAgyApiError, isAgyQuotaError } from "../acp/quota.ts";
import { isAbortError } from "../acp/shared.ts";
import {
  type AgyAcpClientLike,
  AgyFirstResponseTimeoutError,
  AgyQuotaError,
  classifyAcpStopReasonFailure,
} from "./runtime-types.ts";
import { AgyTurnController } from "./turn.ts";

export type AgyToolActivity = Exclude<
  AgyActivity,
  { type: "context_usage" | "thinking_delta" | "text_delta" }
>;

export interface TurnGuard {
  controller: AgyTurnController;
  acpTools: Map<string, AgyToolView>;
  quotaTracker: AgyQuotaTurnTracker;
  promptAbort: AbortController;
  noteFirstResponse: () => void;
  isFirstResponseSeen: () => boolean;
  armWatchdog: (remainingWatchdogMs: number, onTimeout: () => void) => void;
  disarm: () => void;
  requestAbort: () => void;
}

/** Create per-turn controller, ACP tool state, quota tracker, and first-response watchdog guard. */
export function createTurnGuard(
  externalSignal: AbortSignal | undefined,
  onAbort?: () => void,
): TurnGuard {
  const controller = new AgyTurnController();
  const acpTools = new Map<string, AgyToolView>();
  const quotaTracker = new AgyQuotaTurnTracker();
  const promptAbort = new AbortController();

  let sawFirstResponse = false;
  let timeoutTimer: ReturnType<typeof setTimeout> | undefined;

  const noteFirstResponse = () => {
    if (sawFirstResponse) return;
    sawFirstResponse = true;
    clearTimeout(timeoutTimer);
  };

  const requestAbort = () => {
    if (promptAbort.signal.aborted) return;
    clearTimeout(timeoutTimer);
    promptAbort.abort();
    onAbort?.();
  };

  if (externalSignal?.aborted) requestAbort();
  else externalSignal?.addEventListener("abort", requestAbort, { once: true });

  return {
    controller,
    acpTools,
    quotaTracker,
    promptAbort,
    noteFirstResponse,
    isFirstResponseSeen: () => sawFirstResponse,
    armWatchdog: (remainingWatchdogMs, onTimeout) => {
      if (sawFirstResponse || promptAbort.signal.aborted) return;
      timeoutTimer = setTimeout(onTimeout, remainingWatchdogMs);
      timeoutTimer.unref();
    },
    disarm: () => {
      externalSignal?.removeEventListener("abort", requestAbort);
      clearTimeout(timeoutTimer);
    },
    requestAbort,
  };
}

/** Stream one `session/prompt` invocation through `guard`, routing updates, banners, and settlement. */
export async function runWatchedPromptTurn(opts: {
  client: AgyAcpClientLike;
  sessionId: string;
  outboundPrompt: AcpContentBlock[];
  guard: TurnGuard;
  effectiveTimeoutMs: number;
  remainingWatchdogMs: number;
  onTimeout: () => void;
  onDelta?: () => void;
  onToolActivity?: (activity: AgyToolActivity) => void;
  onConfigOptionsUpdate?: (configOptions: AgyAcpConfigOption[]) => void;
  onBeforeExit?: () => void;
  onPartialProgress?: () => void;
  formatApiError?: (message: string, afterToolActivity: boolean) => Error | undefined;
  onQuotaError?: (message: string) => void;
  onCompleted?: (lastMessageId?: string) => void;
  onUnhandledError?: (error: Error) => Error | void;
  onFinally?: () => Promise<void> | void;
}): Promise<void> {
  const { client, sessionId, outboundPrompt, guard } = opts;
  const { controller, acpTools, quotaTracker, promptAbort, noteFirstResponse } = guard;
  let lastMessageId: string | undefined;

  guard.armWatchdog(opts.remainingWatchdogMs, () => {
    guard.disarm();
    controller.finish(new AgyFirstResponseTimeoutError(opts.effectiveTimeoutMs));
    try {
      client.cancelSession(sessionId);
    } catch {
      // Best-effort cancel before retiring the worker.
    }
    opts.onTimeout();
  });

  const cancel = () => {
    opts.onPartialProgress?.();
    controller.finish({ stopReason: "aborted" });
  };
  const failQuota = (message: string) => {
    opts.onQuotaError?.(message);
    controller.finish(new AgyQuotaError(message));
  };

  try {
    const promptResult = await client.prompt(sessionId, outboundPrompt, {
      signal: promptAbort.signal,
      onUpdate: (update) => {
        if (controller.isSettled) return;
        const configOptions = extractAcpConfigOptionUpdate(update);
        if (configOptions) {
          opts.onConfigOptionsUpdate?.(configOptions);
          return;
        }
        const activity = acpUpdateToActivity(update, acpTools);
        if (!activity) return;

        if (activity.type === "context_usage") {
          // Pre-turn `usage_update` (usedTokens === 0) must not disarm the watchdog or quota guard.
          if (activity.usedTokens > 0) {
            noteFirstResponse();
            quotaTracker.ruleOutBanner();
          }
          controller.pushActivity(activity);
          return;
        }

        noteFirstResponse();

        if (activity.type === "thinking_delta" || activity.type === "text_delta") {
          if (activity.messageId) lastMessageId = activity.messageId;
          if (activity.type === "thinking_delta") quotaTracker.ruleOutBanner();
          else quotaTracker.noteText(activity.text);
          opts.onDelta?.();
          controller.pushActivity(activity);
          return;
        }

        opts.onToolActivity?.(activity);
      },
    });

    if (controller.isSettled) return;
    opts.onBeforeExit?.();
    if (promptAbort.signal.aborted || promptResult.stopReason === "cancelled") return cancel();

    const usage = normalizeAcpPromptUsage(promptResult.usage);
    const banner = quotaTracker.detectTurnErrorBanner(usage);
    if (banner) {
      const afterTool = quotaTracker.hasToolActivity;
      if (afterTool) opts.onPartialProgress?.();
      if (banner.kind === "quota") return failQuota(banner.message);
      controller.finish(
        opts.formatApiError?.(banner.message, afterTool) ??
          new Error(formatAgyApiError(banner.message)),
      );
      return;
    }

    const stopError = classifyAcpStopReasonFailure(promptResult.stopReason);
    if (stopError) return controller.finish(new Error(stopError));

    opts.onCompleted?.(lastMessageId);
    controller.finish({ stopReason: promptResult.stopReason, usage });
  } catch (err) {
    if (controller.isSettled) return;
    opts.onBeforeExit?.();
    if (promptAbort.signal.aborted || isAbortError(err)) return cancel();

    if (quotaTracker.hasToolActivity) opts.onPartialProgress?.();
    const error = err instanceof Error ? err : new Error(String(err));
    if (isAgyQuotaError(error.message)) return failQuota(error.message);
    controller.finish(opts.onUnhandledError?.(error) ?? error);
  } finally {
    guard.disarm();
    await opts.onFinally?.();
  }
}
