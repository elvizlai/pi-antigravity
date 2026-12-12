import { randomUUID } from "node:crypto";
import { isDeepStrictEqual } from "node:util";
import {
  type Api,
  type AssistantMessage,
  type AssistantMessageEventStream,
  calculateCost,
  createAssistantMessageEventStream,
  getCurrentTools,
  type JsonObject,
  type Model,
  type SimpleStreamOptions,
  type TextContent,
  type ThinkingContent,
  type ToolCall,
  type TranscriptContext,
  type Usage,
} from "@earendil-works/pi-ai";
import type { AcpContentBlock } from "../acp/client.ts";
import type { AgyUsage } from "../acp/events.ts";
import type { AgyExecutionMode } from "../acp/models.ts";
import { classifyAgyApiError, mayBeAgyErrorBanner, parseAgyErrorBanner } from "../acp/quota.ts";
import { isAbortError } from "../acp/shared.ts";
import { type BridgeToolDef, WRAPPER_TOOL_NAME } from "../bridge/server.ts";
import {
  buildSeededSessionPrompt,
  extractSystemPromptAppend,
  extractTrailingUserPrompt,
} from "./prompt.ts";
import type { AgyRuntime } from "./runtime.ts";
import type { AgyForkSource, SessionEntryLike } from "./state.ts";
import type { AgyReplayStore } from "./turn.ts";

export interface AgyStreamPayload {
  modelId: string;
  effort?: string;
  executionMode?: AgyExecutionMode;
  prompt: AcpContentBlock[];
  systemPromptAppend?: string;
}

export interface AgyStreamDeps {
  getRuntime: () => AgyRuntime;
  getSessionId: () => string;
  appendUsage?: (modelId: string, usage: Usage) => void;
  getBranchEntries: () => readonly SessionEntryLike[];
  getAllEntries?: () => readonly SessionEntryLike[];
  getPendingForkSource?: () => AgyForkSource | undefined;
  requireMatchingSessionId?: () => boolean;
  getExecutionMode?: () => AgyExecutionMode;
  getMainToolNames?: () => readonly string[];
  replayStore: AgyReplayStore;
  now?: () => number;
}

function zeroUsage(): Usage {
  return {
    input: 0,
    output: 0,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens: 0,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
}

export function toPiUsage(
  usage: AgyUsage | undefined,
  model: Model<Api>,
  contextTokens?: number,
  recordRemainder?: (usage: Usage) => void,
): Usage {
  const hasContextTokens =
    typeof contextTokens === "number" && Number.isFinite(contextTokens) && contextTokens > 0;
  if (!usage && !hasContextTokens) return zeroUsage();

  const rawInput = Math.max(0, usage?.inputTokens ?? 0);
  const rawOutput = Math.max(0, usage?.outputTokens ?? 0);
  const rawCacheRead = Math.max(0, usage?.cachedReadTokens ?? 0);
  const rawCacheWrite = Math.max(0, usage?.cachedWriteTokens ?? 0);
  const rawReasoning =
    usage?.thoughtTokens !== undefined ? Math.max(0, usage.thoughtTokens) : undefined;
  const rawPrompt = rawInput + rawCacheRead + rawCacheWrite;
  const rawComponentSum = rawPrompt + rawOutput;
  const rawTotal = Math.max(usage?.totalTokens ?? 0, rawComponentSum);

  let input = rawInput;
  let output = rawOutput;
  let cacheRead = rawCacheRead;
  let cacheWrite = rawCacheWrite;
  let reasoning = rawReasoning;
  const totalTokens = hasContextTokens ? Math.round(contextTokens) : rawTotal;

  // ACP `PromptResponse.usage` accumulates across every internal LLM call in the turn,
  // whereas Pi expects `AssistantMessage.usage` to describe a single step (`isContextOverflow`
  // checks `input + cacheRead > contextWindow` when `stopReason === "stop"`). When the final
  // step's `usage_update.used` (`totalTokens`) is smaller than `rawTotal`, scale the cumulative
  // breakdown proportionally into `totalTokens`.
  if (hasContextTokens && rawTotal > totalTokens) {
    const scale = totalTokens / rawTotal;
    output = rawOutput > 0 ? Math.min(totalTokens, Math.max(1, Math.round(rawOutput * scale))) : 0;
    const promptBudget = Math.min(
      Math.max(0, totalTokens - output),
      rawPrompt > 0 ? Math.round(rawPrompt * scale) : 0,
    );
    if (rawPrompt > 0 && promptBudget > 0) {
      const promptScale = promptBudget / rawPrompt;
      cacheRead = Math.min(promptBudget, Math.round(rawCacheRead * promptScale));
      cacheWrite = Math.min(promptBudget - cacheRead, Math.round(rawCacheWrite * promptScale));
      input = Math.min(rawInput, Math.max(0, promptBudget - cacheRead - cacheWrite));
    } else {
      input = 0;
      cacheRead = 0;
      cacheWrite = 0;
    }
    if (rawReasoning !== undefined) {
      const scaledReasoning = rawReasoning > 0 ? Math.max(1, Math.round(rawReasoning * scale)) : 0;
      reasoning = rawReasoning <= rawOutput ? Math.min(output, scaledReasoning) : scaledReasoning;
    }
    // Pi counts usage entries in session totals, but not in context or overflow checks.
    const remainder = rawComponentSum - input - output - cacheRead - cacheWrite;
    if (recordRemainder && remainder > 0) {
      recordRemainder(
        pricedUsage(model, {
          input: rawInput - input,
          output: rawOutput - output,
          cacheRead: rawCacheRead - cacheRead,
          cacheWrite: rawCacheWrite - cacheWrite,
          totalTokens: remainder,
          reasoning: rawReasoning === undefined ? undefined : rawReasoning - (reasoning ?? 0),
        }),
      );
    }
  }

  return pricedUsage(model, { input, output, cacheRead, cacheWrite, totalTokens, reasoning });
}

function pricedUsage(model: Model<Api>, tokens: Omit<Usage, "cost">): Usage {
  const usage = { ...zeroUsage(), ...tokens };
  calculateCost(model, usage);
  return usage;
}

/**
 * Create the `streamSimple` provider handler for Antigravity ACP.
 *
 * Emits strictly append-only Pi content block indices, invokes `options.onPayload`
 * and `options.onProviderStreamEvent`, forwards `options.env` and `options.timeoutMs`,
 * and records native `agy` tools in `AgyReplayStore` under the `antigravity` wrapper.
 */
export function createAntigravityStreamSimple(
  deps: AgyStreamDeps,
): (
  model: Model<Api>,
  context: TranscriptContext,
  options?: SimpleStreamOptions,
) => AssistantMessageEventStream {
  return (model, context, options) => {
    const stream = createAssistantMessageEventStream();
    const partial: AssistantMessage = {
      role: "assistant",
      content: [],
      api: model.api,
      provider: model.provider,
      model: model.id,
      usage: zeroUsage(),
      stopReason: "pending",
      timestamp: deps.now?.() ?? Date.now(),
    };

    void (async () => {
      let activeBlock:
        | { kind: "thinking"; index: number }
        | { kind: "text"; index: number }
        | undefined;
      let detachAbort: (() => void) | undefined;
      let activeTurnHandle: { onConsumed?: () => void } | undefined;

      const appendText = (text: string) => {
        if (activeBlock?.kind !== "text") {
          closeActiveBlock();
          const index = partial.content.length;
          partial.content.push({ type: "text", text: "" });
          activeBlock = { kind: "text", index };
          stream.push({ type: "text_start", contentIndex: index, partial });
        }
        const block = partial.content[activeBlock.index] as TextContent;
        block.text += text;
        stream.push({
          type: "text_delta",
          contentIndex: activeBlock.index,
          delta: text,
          partial,
        });
      };

      // A banner may be split across ACP updates. Keep provider events intact and
      // suppress the Pi text only when the turn actually fails with that banner.
      let pendingBanner = "";
      const flushBanner = (failure?: unknown) => {
        if (!pendingBanner) return;
        const text = pendingBanner;
        pendingBanner = "";
        if (failure instanceof Error) {
          const banner = parseAgyErrorBanner(text);
          if (
            banner &&
            (failure.message.includes(banner.message) ||
              failure.message === classifyAgyApiError(banner.message).message)
          ) {
            return;
          }
        }
        appendText(text);
      };

      const closeActiveBlock = () => {
        if (!activeBlock) return;
        const { kind, index } = activeBlock;
        activeBlock = undefined;
        if (kind === "thinking") {
          const content = (partial.content[index] as ThinkingContent).thinking;
          stream.push({ type: "thinking_end", contentIndex: index, content, partial });
        } else {
          const content = (partial.content[index] as TextContent).text;
          stream.push({ type: "text_end", contentIndex: index, content, partial });
        }
      };

      const appendToolCall = (callId: string, name: string, args: JsonObject) => {
        closeActiveBlock();
        const contentIndex = partial.content.length;
        const toolCall: ToolCall = { type: "toolCall", id: callId, name, arguments: {} };
        partial.content.push(toolCall);
        stream.push({ type: "toolcall_start", contentIndex, partial });
        const serialized = JSON.stringify(args);
        if (serialized) {
          stream.push({ type: "toolcall_delta", contentIndex, delta: serialized, partial });
        }
        toolCall.arguments = args;
        stream.push({ type: "toolcall_end", contentIndex, toolCall, partial });
      };

      try {
        stream.push({ type: "start", partial });

        const allowImages = model.input.includes("image");
        const mainSessionId = deps.getSessionId();
        const runtime = deps.getRuntime();
        const contextTools: BridgeToolDef[] = getCurrentTools(context.messages)
          .filter((tool) => tool.name !== WRAPPER_TOOL_NAME)
          .map((tool) => ({
            name: tool.name,
            description: tool.description ?? "",
            parameters: tool.parameters,
          }));
        // Pi projects hidden declarations out of the entire transcript. An
        // empty projected loadout is authoritative, not a request for all tools.
        const hasSystem = context.messages.some((msg) => msg.role === "system");
        const isAuxContinuation = runtime.matchesAuxiliaryTurn(context.messages);
        const sessionMismatch =
          options?.sessionId !== undefined
            ? options.sessionId !== mainSessionId
            : Boolean(deps.requireMatchingSessionId?.());
        const forceNoTools = options?.toolChoice === "none";
        const forceIsolated =
          options?.disableContinuation === true ||
          options?.cacheRetention === "none" ||
          sessionMismatch;
        const mainToolNames = deps.getMainToolNames?.();
        const hasForeignTools =
          Boolean(mainToolNames && mainToolNames.length > 0 && contextTools.length > 0) &&
          (() => {
            const known = new Set(mainToolNames);
            return contextTools.some((tool) => !known.has(tool.name));
          })();
        const isAuxiliaryWithTools =
          isAuxContinuation ||
          (!forceNoTools && contextTools.length > 0 && (hasForeignTools || forceIsolated));
        const isEphemeral = !isAuxiliaryWithTools && (forceNoTools || forceIsolated);

        const systemPromptAppend = extractSystemPromptAppend(context.messages, {
          omitPiToolSections: !isAuxiliaryWithTools && (isEphemeral || runtime.toolMode !== "pi"),
        });
        // TODO(acp:pi): reconcile edits to previously sent messages when agy supports
        // replacing structured history. In 1.5.30 session/load replays history to us;
        // a text seed cannot preserve roles, prior media or complete tool results.
        const initialPayload: AgyStreamPayload = {
          modelId: model.id,
          effort: options?.reasoning,
          executionMode:
            isEphemeral || isAuxiliaryWithTools ? "default" : deps.getExecutionMode?.(),
          prompt: isAuxContinuation
            ? []
            : isEphemeral || isAuxiliaryWithTools
              ? buildSeededSessionPrompt(context.messages, { allowImages })
              : extractTrailingUserPrompt(context.messages, { allowImages }),
          systemPromptAppend,
        };

        let payload = initialPayload;
        let promptReplaced = false;
        if (options?.onPayload) {
          // Hooks may edit blocks in place or clone an unchanged request. Snapshot
          // only the live text/image blocks, never the transcript or media bytes.
          const original = initialPayload.prompt.map((block) => ({ ...block }));
          const replaced = await options.onPayload(initialPayload, model);
          if (replaced && typeof replaced === "object") {
            const candidate = replaced as Partial<AgyStreamPayload>;
            payload = {
              modelId: typeof candidate.modelId === "string" ? candidate.modelId : payload.modelId,
              effort: candidate.effort ?? payload.effort,
              executionMode: candidate.executionMode ?? payload.executionMode,
              prompt: Array.isArray(candidate.prompt) ? candidate.prompt : payload.prompt,
              systemPromptAppend:
                candidate.systemPromptAppend !== undefined
                  ? candidate.systemPromptAppend
                  : payload.systemPromptAppend,
            };
          }
          promptReplaced = !isDeepStrictEqual(payload.prompt, original);
        }

        const turn = isAuxiliaryWithTools
          ? await runtime.startOrContinueAuxiliaryTurn({
              modelId: payload.modelId,
              effort: payload.effort,
              prompt: payload.prompt,
              systemPromptAppend: payload.systemPromptAppend,
              tools: contextTools,
              messages: context.messages,
              env: options?.env,
              timeoutMs: options?.timeoutMs,
              signal: options?.signal,
            })
          : isEphemeral
            ? await runtime.startEphemeralTurn({
                modelId: payload.modelId,
                effort: payload.effort,
                prompt: payload.prompt,
                systemPromptAppend: payload.systemPromptAppend,
                env: options?.env,
                timeoutMs: options?.timeoutMs,
                signal: options?.signal,
              })
            : await runtime.startOrContinueTurn({
                modelId: payload.modelId,
                effort: payload.effort,
                executionMode: payload.executionMode,
                prompt: payload.prompt,
                promptReplaced,
                allowImages,
                systemPromptAppend: payload.systemPromptAppend,
                tools: hasSystem ? contextTools : undefined,
                messages: context.messages,
                sessionId: mainSessionId,
                getBranchEntries: deps.getBranchEntries,
                getAllEntries: deps.getAllEntries,
                forkSource: deps.getPendingForkSource?.(),
                env: options?.env,
                timeoutMs: options?.timeoutMs,
                signal: options?.signal,
              });
        activeTurnHandle = turn;

        if (options?.signal) {
          const onAbort = () => turn.signalTurnAbort();
          if (options.signal.aborted) {
            onAbort();
          } else {
            options.signal.addEventListener("abort", onAbort, { once: true });
            detachAbort = () => options.signal?.removeEventListener("abort", onAbort);
          }
        }

        let hasAnyToolCall = false;

        const waveResult = await turn.controller.drainWave(
          async (activity) => {
            if (options?.onProviderStreamEvent) {
              await options.onProviderStreamEvent(activity, model);
            }

            if (activity.type !== "text_delta" && activity.type !== "context_usage") flushBanner();
            switch (activity.type) {
              case "thinking_delta": {
                if (!activity.text) break;
                if (activeBlock?.kind !== "thinking") {
                  closeActiveBlock();
                  const index = partial.content.length;
                  partial.content.push({ type: "thinking", thinking: "" });
                  activeBlock = { kind: "thinking", index };
                  stream.push({ type: "thinking_start", contentIndex: index, partial });
                }
                const block = partial.content[activeBlock.index] as ThinkingContent;
                block.thinking += activity.text;
                stream.push({
                  type: "thinking_delta",
                  contentIndex: activeBlock.index,
                  delta: activity.text,
                  partial,
                });
                break;
              }

              case "text_delta": {
                const text = pendingBanner + activity.text;
                if (!activeBlock && mayBeAgyErrorBanner(text)) {
                  pendingBanner = text;
                } else {
                  pendingBanner = "";
                  appendText(text);
                }
                break;
              }

              case "bridge_call": {
                hasAnyToolCall = true;
                appendToolCall(activity.callId, activity.name, activity.args);
                break;
              }

              case "tool_done": {
                const replayId = `agy_${randomUUID()}`;
                deps.replayStore.record(replayId, {
                  title: activity.title,
                  kind: activity.kind,
                  output: activity.output,
                  durationSeconds: activity.durationSeconds,
                });
                hasAnyToolCall = true;
                appendToolCall(replayId, WRAPPER_TOOL_NAME, {
                  tool: activity.title,
                  ...(activity.kind ? { kind: activity.kind } : {}),
                  ...(activity.locations && activity.locations.length > 0
                    ? { locations: activity.locations }
                    : {}),
                  input: activity.rawInput ?? {},
                });
                break;
              }

              case "tool_error": {
                const replayId = `agy_${randomUUID()}`;
                deps.replayStore.record(replayId, {
                  title: activity.title,
                  kind: activity.kind,
                  error: activity.message,
                  durationSeconds: activity.durationSeconds,
                });
                hasAnyToolCall = true;
                appendToolCall(replayId, WRAPPER_TOOL_NAME, {
                  tool: activity.title,
                  ...(activity.kind ? { kind: activity.kind } : {}),
                  ...(activity.locations && activity.locations.length > 0
                    ? { locations: activity.locations }
                    : {}),
                  input: activity.rawInput ?? {},
                });
                break;
              }

              default:
                break;
            }
          },
          { signal: options?.signal },
        );

        detachAbort?.();
        flushBanner();
        closeActiveBlock();

        if (waveResult.wave === "aborted") {
          activeTurnHandle?.onConsumed?.();
          partial.stopReason = "aborted";
          partial.errorMessage = "Request was aborted.";
          stream.push({ type: "error", reason: "aborted", error: partial });
          stream.end(partial);
          return;
        }

        if (waveResult.wave === "tool_wave") {
          if (waveResult.contextTokens && waveResult.contextTokens > 0) {
            partial.usage = { ...zeroUsage(), totalTokens: waveResult.contextTokens };
          }
          partial.stopReason = "toolUse";
          stream.push({ type: "done", reason: "toolUse", message: partial });
          stream.end(partial);
          return;
        }

        const settled = waveResult.result;
        if (settled.status === "aborted") {
          activeTurnHandle?.onConsumed?.();
          partial.stopReason = "aborted";
          partial.errorMessage = "Antigravity turn aborted.";
          stream.push({ type: "error", reason: "aborted", error: partial });
          stream.end(partial);
          return;
        }

        partial.usage = toPiUsage(settled.usage, model, settled.contextTokens, (usage) => {
          if (!isEphemeral && !isAuxiliaryWithTools && mainSessionId === deps.getSessionId()) {
            deps.appendUsage?.(payload.modelId, usage);
          }
        });

        if (hasAnyToolCall) {
          activeTurnHandle?.onConsumed?.();
          partial.stopReason = "toolUse";
          stream.push({ type: "done", reason: "toolUse", message: partial });
          stream.end(partial);
          return;
        }

        activeTurnHandle?.onConsumed?.();
        const reason = settled.stopReason === "max_tokens" ? "length" : "stop";
        partial.stopReason = reason;
        stream.push({ type: "done", reason, message: partial });
        stream.end(partial);
      } catch (err) {
        detachAbort?.();
        flushBanner(err);
        closeActiveBlock();
        activeTurnHandle?.onConsumed?.();
        const isAbort = Boolean(options?.signal?.aborted) || isAbortError(err);
        partial.stopReason = isAbort ? "aborted" : "error";
        partial.errorMessage = err instanceof Error ? err.message : String(err);
        stream.push({
          type: "error",
          reason: isAbort ? "aborted" : "error",
          error: partial,
        });
        stream.end(partial);
      }
    })();

    return stream;
  };
}
