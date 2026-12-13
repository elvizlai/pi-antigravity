import type { JsonObject } from "@earendil-works/pi-ai";
import type { AgyActivity, AgyUsage } from "../acp/events.ts";

export type AgyTurnActivity =
  | AgyActivity
  | { type: "bridge_call"; callId: string; name: string; args: JsonObject };

/** Recorded native agy tool execution replayed by the display-only `antigravity` tool. */
export interface RecordedAgyTool {
  title: string;
  kind?: string;
  output?: string;
  error?: string;
  durationSeconds?: number;
}

/** Per-session store mapping synthetic wrapper `toolCallId`s to recorded agy tool output. */
export class AgyReplayStore {
  #results = new Map<string, RecordedAgyTool>();

  record(toolCallId: string, result: RecordedAgyTool): void {
    this.#results.set(toolCallId, result);
  }

  take(toolCallId: string): RecordedAgyTool | undefined {
    const result = this.#results.get(toolCallId);
    this.#results.delete(toolCallId);
    return result;
  }

  clear(): void {
    this.#results.clear();
  }
}

export interface AgyTurnResult {
  stopReason: string;
  usage?: AgyUsage;
  contextTokens?: number;
}

export type AgyTurnWaveResult =
  | { wave: "tool_wave"; contextTokens?: number }
  | { wave: "settled"; result: AgyTurnResult }
  | { wave: "aborted" };

function isToolWaveActivity(activity: AgyTurnActivity): boolean {
  return (
    activity.type === "bridge_call" ||
    activity.type === "tool_done" ||
    activity.type === "tool_error"
  );
}

/**
 * Single-turn async coordinator bridging push-based ACP updates + bridged MCP
 * requests to wave-based Pi `AssistantMessageEventStream` consumers.
 */
export class AgyTurnController {
  #queue: AgyTurnActivity[] = [];
  #notify?: () => void;
  #consumed = false;
  #outcome?: AgyTurnResult | Error;
  #latestContextTokens: number | undefined;

  get isSettled(): boolean {
    return this.#outcome !== undefined;
  }

  get isConsumed(): boolean {
    return this.#consumed;
  }

  pushActivity(activity: AgyTurnActivity): void {
    if (this.isSettled) return;
    if (activity.type === "context_usage" && activity.usedTokens > 0) {
      this.#latestContextTokens = activity.usedTokens;
    }
    this.#queue.push(activity);
    this.#wake();
  }

  /** Remove a still-queued `bridge_call` before it is drained to Pi. */
  dropBridgeCall(callId: string): boolean {
    const index = this.#queue.findIndex(
      (item) => item.type === "bridge_call" && item.callId === callId,
    );
    if (index === -1) return false;
    this.#queue.splice(index, 1);
    return true;
  }

  // Nothing can be enqueued after settlement. Drain the existing activities
  // first, including any tool waves, then deliver this one terminal outcome.
  finish(outcome: AgyTurnResult | Error): void {
    if (this.isSettled) return;
    this.#outcome = outcome;
    this.#wake();
  }

  /**
   * Consume events for the current Pi assistant wave until either:
   * - bridged MCP or native ACP tool calls suspend the turn into a `toolUse` wave,
   * - the underlying ACP turn settles (completed / aborted / error), or
   * - the per-wave `signal` aborts.
   */
  async drainWave(
    onActivity: (activity: AgyTurnActivity) => void | Promise<void>,
    options?: { signal?: AbortSignal },
  ): Promise<AgyTurnWaveResult> {
    const signal = options?.signal;
    const toolWave = (): AgyTurnWaveResult => ({
      wave: "tool_wave",
      ...(this.#latestContextTokens !== undefined
        ? { contextTokens: this.#latestContextTokens }
        : {}),
    });

    let sawToolCall = false;
    while (true) {
      if (signal?.aborted) {
        this.#consumed = true;
        return { wave: "aborted" };
      }

      const next = this.#queue[0];
      if (sawToolCall && (!next || next.type === "thinking_delta" || next.type === "text_delta")) {
        return toolWave();
      }
      if (next) {
        this.#queue.shift();
        await onActivity(next);
        if (isToolWaveActivity(next)) sawToolCall = true;
        continue;
      }

      if (this.#outcome) {
        this.#consumed = true;
        if (this.#outcome instanceof Error) throw this.#outcome;
        return { wave: "settled", result: this.#enrichSettled(this.#outcome) };
      }

      await this.#waitForEvent(signal);
    }
  }

  #enrichSettled(result: AgyTurnResult): AgyTurnResult {
    const contextTokens = result.contextTokens ?? this.#latestContextTokens;
    return contextTokens !== undefined ? { ...result, contextTokens } : result;
  }

  #wake(): void {
    const resolve = this.#notify;
    this.#notify = undefined;
    resolve?.();
  }

  #waitForEvent(signal?: AbortSignal): Promise<void> {
    if (signal?.aborted || this.#queue.length > 0 || this.isSettled) {
      return Promise.resolve();
    }
    return new Promise<void>((resolve) => {
      const onAbort = () => {
        if (this.#notify === done) this.#notify = undefined;
        resolve();
      };
      const done = () => {
        signal?.removeEventListener("abort", onAbort);
        resolve();
      };
      this.#notify = done;
      signal?.addEventListener("abort", onAbort, { once: true });
    });
  }
}
