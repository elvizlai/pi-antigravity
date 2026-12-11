import type { AcpContentBlock } from "../acp/client.ts";
import {
  type AgyActivity,
  type AgyToolView,
  acpUpdateToActivity,
  extractAcpConfigOptionUpdate,
  normalizeAcpPromptUsage,
} from "../acp/events.ts";
import type { AgyAcpConfigOption } from "../acp/models.ts";
import { AgyQuotaTurnTracker, classifyAgyApiError, isAgyQuotaError } from "../acp/quota.ts";
import { isAbortError } from "../acp/shared.ts";
import {
  type AgyAcpClientLike,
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
  isTimedOut: () => boolean;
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

/** Stream one `session/prompt` invocation through `guard`, routing updates, banners, and settlement. */
export async function runWatchedPromptTurn(opts: {
  client: AgyAcpClientLike;
  sessionId: string;
  outboundPrompt: AcpContentBlock[];
  guard: TurnGuard;
  onThinkingDelta?: (activity: Extract<AgyActivity, { type: "thinking_delta" }>) => void;
  onBeforeTextDelta?: () => void;
  onTextDelta?: (activity: Extract<AgyActivity, { type: "text_delta" }>) => void;
  onToolActivity?: (activity: AgyToolActivity) => void;
  onConfigOptionsUpdate?: (configOptions: AgyAcpConfigOption[]) => void;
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
  const { controller, acpTools, quotaTracker, promptAbort, noteFirstResponse, isTimedOut } = guard;
  let lastMessageId: string | undefined;

  try {
    const promptResult = await client.prompt(sessionId, outboundPrompt, {
      signal: promptAbort.signal,
      onUpdate: (update) => {
        if (isTimedOut() || controller.isSettled) return;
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
