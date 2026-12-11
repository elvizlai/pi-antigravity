import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { isContextOverflow, isRetryableAssistantError } from "@earendil-works/pi-ai";
import { ACP_INVALID_PARAMS_CODE, ACP_SESSION_NOT_FOUND_CODE } from "../src/acp/client.ts";
import { AgyPiBridge } from "../src/bridge/server.ts";
import { RETRY_AFTER_TOOL_CONTINUATION_PROMPT } from "../src/provider/prompt.ts";
import {
  type AgyAcpClientLike,
  AgyFirstResponseTimeoutError,
  AgyQuotaError,
  AgyRuntime,
  DEFAULT_FIRST_RESPONSE_TIMEOUT_MS,
} from "../src/provider/runtime.ts";
import { AGY_STATE_ENTRY_TYPE, type AgyConversationState } from "../src/provider/state.ts";
import { createAntigravityStreamSimple } from "../src/provider/stream.ts";
import { AgyReplayStore } from "../src/provider/turn.ts";
import { assertDeltasMatchPartial } from "./delta-replay.ts";
import { makeTranscript, testModel } from "./runtime-test-helpers.ts";

test("first-response stall timeout cancels/disposes hung worker and lets Pi autoRetry recover on fresh worker", async () => {
  let spawnCount = 0;
  let cancelCount = 0;
  let disposeCount = 0;
  const seenEnvs: Array<NodeJS.ProcessEnv | undefined> = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    firstResponseTimeoutMs: 40,
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: (opts) => {
      spawnCount += 1;
      seenEnvs.push(opts.env);
      const attempt = spawnCount;
      let alive = true;
      return {
        get isAlive() {
          return alive;
        },
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: `sess-${attempt}` };
        },
        async resumeSession() {
          return { sessionId: `sess-${attempt}` };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {
          cancelCount += 1;
        },
        async prompt(_sid, _blocks, promptOpts) {
          if (attempt === 1) {
            // Emit pre-turn metadata updates (including used: 0) — watchdog must NOT disarm!
            promptOpts?.onUpdate?.({ sessionUpdate: "config_option_update", configOptions: [] });
            promptOpts?.onUpdate?.({
              sessionUpdate: "available_commands_update",
              availableCommands: [],
            });
            promptOpts?.onUpdate?.({ sessionUpdate: "session_info_update", title: "Say Hi" });
            promptOpts?.onUpdate?.({
              sessionUpdate: "usage_update",
              used: 0,
              size: 1_048_576,
            });
            // Simulate agy stuck silently retrying upstream 429 before emitting any real response.
            return new Promise(() => {});
          }
          // Retry attempt emits first chunk before 40ms, then streams >40ms without false timeout!
          setTimeout(() => {
            promptOpts?.onUpdate?.({
              sessionUpdate: "agent_thought_chunk",
              content: { type: "text", text: "ok" },
            });
          }, 10);
          await new Promise((r) => setTimeout(r, 80));
          promptOpts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "recovered" },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {
          alive = false;
          disposeCount += 1;
        },
      };
    },
  });

  const replayStore = new AgyReplayStore();
  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-s2",
    getBranchEntries: () => [],
    replayStore,
  });

  // Attempt 1 hits 40ms first-event watchdog -> non-stacking error after cancel & dispose.
  const firstStream = streamSimple(
    testModel(),
    makeTranscript([{ role: "user", content: "hello", timestamp: 1 }]),
    { env: { TEST_TOKEN: "abc" } },
  );
  const firstMsg = await firstStream.result();
  assert.equal(firstMsg.stopReason, "error");
  assert.match(firstMsg.errorMessage ?? "", /within .*s — cancelled stalled turn/);
  assert.equal(isRetryableAssistantError(firstMsg), false);
  assert.equal(cancelCount, 1);
  assert.equal(disposeCount, 1);

  // Subsequent turn spawns a fresh client and streams >40ms past first event cleanly.
  const secondStream = streamSimple(
    testModel(),
    makeTranscript([{ role: "user", content: "hello", timestamp: 1 }]),
    { env: { TEST_TOKEN: "abc" } },
  );
  const secondEvents = [];
  for await (const ev of secondStream) secondEvents.push(ev);
  const secondMsg = await secondStream.result();
  assertDeltasMatchPartial(secondEvents);
  assert.equal(secondMsg.stopReason, "stop");
  assert.equal(spawnCount, 2);
  assert.deepEqual(seenEnvs[0], { TEST_TOKEN: "abc" });
  await runtime.dispose();
});

test("fast transient RPC errors remain retryable for Pi built-in autoRetry", async () => {
  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "transient-sess" };
      },
      async resumeSession() {
        return { sessionId: "transient-sess" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {},
      async prompt() {
        throw new Error("503 Service Unavailable");
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-transient",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  const msg = await streamSimple(
    testModel(),
    makeTranscript([{ role: "user", content: "hi", timestamp: 1 }]),
  ).result();
  assert.equal(msg.stopReason, "error");
  assert.equal(isRetryableAssistantError(msg), true);
  await runtime.dispose();
});

test("AgyQuotaError maps to non-retryable Pi error (0 retries) and hooks/env work", async () => {
  let spawnCount = 0;
  const observedStreamEvents: unknown[] = [];
  let payloadSawPrompt = false;

  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: () => {
      spawnCount += 1;
      return {
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: `q-${spawnCount}` };
        },
        async resumeSession() {
          return { sessionId: `q-${spawnCount}` };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "⚠ Individual quota reached. Resets in 3h." },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      };
    },
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-quota",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  const s = streamSimple(
    testModel(),
    makeTranscript([{ role: "user", content: "ping", timestamp: 1 }]),
    {
      onPayload: (payload) => {
        const p = payload as { prompt: Array<{ type: string; text?: string }> };
        payloadSawPrompt = p.prompt[0]?.text === "ping";
        return { ...p, prompt: [{ type: "text", text: "rewritten" }] };
      },
      onProviderStreamEvent: (ev) => {
        observedStreamEvents.push(ev);
      },
    },
  );
  const msg = await s.result();
  assert.equal(payloadSawPrompt, true);
  assert.equal(observedStreamEvents.length > 0, true);
  assert.equal(msg.stopReason, "error");
  assert.match(msg.errorMessage ?? "", /quota exceeded/i);
  assert.equal(isRetryableAssistantError(msg), false);

  assert.equal(DEFAULT_FIRST_RESPONSE_TIMEOUT_MS, 120_000);
  assert.equal(new AgyFirstResponseTimeoutError(120_000).timeoutMs, 120_000);
  assert.match(new AgyQuotaError("Individual quota reached").message, /quota exceeded/i);
  await runtime.dispose();
});

test("upstream ⚠ error banners after tool waves fail with stopReason error (400 non-retryable, 503 retryable) and zero usage", async () => {
  const banners = [
    "\n⚠ FAILED_PRECONDITION (code 400): User location is not supported for the API use.\n",
    "\n⚠ UNAVAILABLE (code 503): Service temporarily unavailable.\n",
  ];

  for (const [idx, banner] of banners.entries()) {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-banner-agents-"));
    const bridge = new AgyPiBridge(`pi-banner-${idx}`);
    bridge.setToolSource(() => [{ name: "read", description: "read", parameters: {} }]);
    bridge.refreshTools();
    await bridge.start();

    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      bridge,
      getToolMode: () => "pi",
      ensureBridge: async () => true,
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: `banner-sess-${idx}` };
        },
        async resumeSession() {
          return { sessionId: `banner-sess-${idx}` };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          opts?.onUpdate?.({ sessionUpdate: "usage_update", used: 25_000, size: 1_048_576 });
          await fetch(bridge.url!, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 1,
              method: "tools/call",
              params: { name: "pi__read", arguments: { path: "note.txt" } },
            }),
          });
          // Final step fails without agent_thought_chunk or usage_update.
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: banner },
          });
          return {
            stopReason: "end_turn",
            usage: {
              inputTokens: 125_102,
              outputTokens: 25_705,
              cachedReadTokens: 1_249_616,
              totalTokens: 1_400_423,
            },
          };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => `pi-banner-${idx}`,
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });

    try {
      let messages: unknown[] = [{ role: "user", content: "check", timestamp: 1 }];
      const wave1 = streamSimple(testModel(), makeTranscript(messages));
      const msg1 = await wave1.result();
      assert.equal(msg1.stopReason, "toolUse");
      const toolCall = msg1.content.find((b) => b.type === "toolCall");
      assert.ok(toolCall && toolCall.type === "toolCall");

      messages = [
        ...messages,
        msg1,
        {
          role: "toolResult",
          toolCallId: toolCall.id,
          toolName: "read",
          content: [{ type: "text", text: "ok" }],
          isError: false,
          timestamp: 2,
        },
      ];

      const wave2 = streamSimple(testModel(), makeTranscript(messages));
      const msg2 = await wave2.result();
      assert.equal(msg2.stopReason, "error");
      assert.equal(msg2.usage.totalTokens, 0);
      assert.equal(isRetryableAssistantError(msg2), idx === 1);
      if (idx === 0) {
        assert.match(msg2.errorMessage ?? "", /FAILED_PRECONDITION \(code 400\)/);
      } else {
        assert.match(msg2.errorMessage ?? "", /UNAVAILABLE \(code 503\)/);
      }
    } finally {
      await runtime.dispose();
      await bridge.close();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }
});

test("transient NOT_FOUND (code 404) recovery: fail-fast on cold turn 1, retryable after progress, and non-empty tool-retry continuation", async () => {
  // 1. Cold Turn 1 immediate 404 (no prior turns, no tool activity) -> non-retryable, no persisted state.
  {
    const persisted: AgyConversationState[] = [];
    const runtime = new AgyRuntime({
      cwd: "/work",
      getToolMode: () => "native",
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      onPersistedState: (s) => persisted.push(s),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: "cold-404-sess" };
        },
        async resumeSession() {
          return { sessionId: "cold-404-sess" };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: {
              type: "text",
              text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n",
            },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-cold-404",
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });

    try {
      const msg = await streamSimple(
        testModel(),
        makeTranscript([{ role: "user", content: "hi", timestamp: 1 }]),
        { sessionId: "pi-cold-404" },
      ).result();
      assert.equal(msg.stopReason, "error");
      assert.equal(isRetryableAssistantError(msg), false);
      assert.match(msg.errorMessage ?? "", /NOT_FOUND \(code 404\)/);
      assert.equal(persisted.length, 0);
    } finally {
      await runtime.dispose();
    }
  }

  // 2. Turn 1 mid-turn 404 after tool wave -> persists turns=1, marks error retryable,
  //    and subsequent Pi auto-retry (ending in toolResult) reuses the same ACP session
  //    with RETRY_AFTER_TOOL_CONTINUATION_PROMPT (neither [] nor <conversation_history>).
  // 3. Established Turn 2+ immediate 404 (turns >= 1, no tool wave in Turn 2) -> retryable.
  {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-404-retry-"));
    const bridge = new AgyPiBridge("pi-404-retry");
    bridge.setToolSource(() => [{ name: "read", description: "read", parameters: {} }]);
    bridge.refreshTools();
    await bridge.start();

    const persisted: AgyConversationState[] = [];
    const seenPrompts: unknown[] = [];
    let newSessionCount = 0;
    let promptCall = 0;

    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      bridge,
      getToolMode: () => "pi",
      ensureBridge: async () => true,
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      onPersistedState: (s) => persisted.push(s),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          newSessionCount += 1;
          return { sessionId: `retry-sess-${newSessionCount}` };
        },
        async resumeSession(opts) {
          return { sessionId: opts.sessionId };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, blocks, opts) {
          promptCall += 1;
          seenPrompts.push(blocks);
          if (promptCall === 1) {
            opts?.onUpdate?.({ sessionUpdate: "usage_update", used: 25_000, size: 1_048_576 });
            await fetch(bridge.url!, {
              method: "POST",
              headers: { "content-type": "application/json" },
              body: JSON.stringify({
                jsonrpc: "2.0",
                id: 1,
                method: "tools/call",
                params: { name: "pi__read", arguments: { path: "note.txt" } },
              }),
            });
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: {
                type: "text",
                text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n",
              },
            });
            return { stopReason: "end_turn" };
          }
          if (promptCall === 2) {
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "Recovered answer." },
            });
            return {
              stopReason: "end_turn",
              usage: { inputTokens: 100, outputTokens: 20, totalTokens: 120 },
            };
          }
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: {
              type: "text",
              text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n",
            },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-404-retry",
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });

    try {
      let messages: unknown[] = [{ role: "user", content: "inspect note.txt", timestamp: 1 }];
      const wave1 = streamSimple(testModel(), makeTranscript(messages), {
        sessionId: "pi-404-retry",
      });
      const msg1 = await wave1.result();
      assert.equal(msg1.stopReason, "toolUse");
      const toolCall = msg1.content.find((b) => b.type === "toolCall");
      assert.ok(toolCall && toolCall.type === "toolCall");

      messages = [
        ...messages,
        msg1,
        {
          role: "toolResult",
          toolCallId: toolCall.id,
          toolName: "read",
          content: [{ type: "text", text: "file body" }],
          isError: false,
          timestamp: 2,
        },
      ];

      const wave2 = streamSimple(testModel(), makeTranscript(messages), {
        sessionId: "pi-404-retry",
      });
      const msg2 = await wave2.result();
      assert.equal(msg2.stopReason, "error");
      assert.equal(isRetryableAssistantError(msg2), true);
      assert.match(
        msg2.errorMessage ?? "",
        /Upstream provider returned an error: NOT_FOUND \(code 404\)/,
      );
      assert.equal(persisted.length, 1);
      assert.equal(persisted[0]?.turns, 1);
      assert.equal(persisted[0]?.conversationId, "retry-sess-1");

      // Simulate Pi autoRetry after `_omitRecoveryAttempt(msg2)`: trailing messages end at `toolResult`.
      const retryWave = streamSimple(testModel(), makeTranscript(messages), {
        sessionId: "pi-404-retry",
      });
      const retryMsg = await retryWave.result();
      assert.equal(retryMsg.stopReason, "stop");
      assert.equal(newSessionCount, 1);
      assert.deepEqual(seenPrompts[1], [
        { type: "text", text: RETRY_AFTER_TOOL_CONTINUATION_PROMPT },
      ]);

      // Turn 2 immediate 404 (without new tool calls) is still retryable because turns >= 1.
      const turn2Messages = [
        ...messages,
        retryMsg,
        { role: "user", content: "next turn", timestamp: 3 },
      ];
      const turn2 = await streamSimple(testModel(), makeTranscript(turn2Messages), {
        sessionId: "pi-404-retry",
      }).result();
      assert.equal(turn2.stopReason, "error");
      assert.equal(isRetryableAssistantError(turn2), true);
    } finally {
      await runtime.dispose();
      await bridge.close();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }

  // 4. Mid-turn retry when `resumeSession` fails and falls back to a fresh session (shouldSeedHistory = true):
  //    sends seeded <conversation_history> (omitting errored assistant banner) + RETRY_AFTER_TOOL_CONTINUATION_PROMPT.
  {
    const seenPrompts: unknown[] = [];
    let newSessionCount = 0;

    const runtime = new AgyRuntime({
      cwd: "/work",
      getToolMode: () => "native",
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          newSessionCount += 1;
          return { sessionId: `fallback-sess-${newSessionCount}` };
        },
        async resumeSession() {
          throw new Error("session expired on worker");
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, blocks, opts) {
          seenPrompts.push(blocks);
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "Reseeded answer." },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      }),
    });

    const marker = {
      type: "custom",
      customType: AGY_STATE_ENTRY_TYPE,
      data: {
        version: 1,
        kind: "conversation",
        sessionId: "pi-reseed-404",
        conversationId: "dead-acp-sess",
        cwd: "/work",
        turns: 1,
      },
    };
    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-reseed-404",
      getBranchEntries: () => [marker],
      replayStore: new AgyReplayStore(),
    });

    try {
      const projectedForRetry = [
        { role: "user", content: "initial request", timestamp: 1 },
        {
          role: "assistant",
          content: [
            { type: "text", text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n" },
          ],
          api: "antigravity-acp",
          provider: "antigravity",
          model: "gemini-4-hydrogen",
          usage: {} as never,
          stopReason: "error",
          errorMessage: "NOT_FOUND (code 404): Requested entity was not found.",
          timestamp: 2,
        },
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "c1", name: "read", arguments: { path: "a.ts" } }],
          api: "antigravity-acp",
          provider: "antigravity",
          model: "gemini-4-hydrogen",
          usage: {} as never,
          stopReason: "toolUse",
          timestamp: 3,
        },
        {
          role: "toolResult",
          toolCallId: "c1",
          toolName: "read",
          content: [{ type: "text", text: "const x = 1;" }],
          isError: false,
          timestamp: 4,
        },
      ];
      const msg = await streamSimple(testModel(), makeTranscript(projectedForRetry), {
        sessionId: "pi-reseed-404",
      }).result();
      assert.equal(msg.stopReason, "stop");
      assert.equal(newSessionCount, 1);
      assert.equal(seenPrompts.length, 1);
      const blocks = seenPrompts[0] as Array<{ type: string; text?: string }>;
      assert.equal(blocks.length, 1);
      const promptText = blocks[0]?.text ?? "";
      assert.match(promptText, /<conversation_history>/);
      assert.match(promptText, /initial request/);
      assert.match(promptText, /const x = 1;/);
      assert.ok(promptText.endsWith(RETRY_AFTER_TOOL_CONTINUATION_PROMPT));
      assert.equal(promptText.includes("NOT_FOUND"), false);
    } finally {
      await runtime.dispose();
    }
  }
});

test("stale worker model catalog (MODEL_PLACEHOLDER_*) disposes poisoned worker, marks retryable, and recovers via fresh worker", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-stale-catalog-"));
  const bridge = new AgyPiBridge("pi-stale-catalog");
  bridge.setToolSource(() => [{ name: "bash", description: "run bash", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  const workerEvents: Array<{ workerId: number; event: string }> = [];
  const seenPrompts: Array<{ workerId: number; sessionId: string; blocks: unknown[] }> = [];
  let workerSeq = 0;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-stale",
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: () => {
      const workerId = ++workerSeq;
      let alive = true;
      workerEvents.push({ workerId, event: "spawn" });
      return {
        get isAlive() {
          return alive;
        },
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          workerEvents.push({ workerId, event: "newSession" });
          return { sessionId: `stale-sess-${workerId}` };
        },
        async resumeSession(opts) {
          workerEvents.push({ workerId, event: `resumeSession:${opts.sessionId}` });
          return { sessionId: opts.sessionId };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(sid, blocks, opts) {
          seenPrompts.push({ workerId, sessionId: sid, blocks: [...blocks] });

          // Worker 1 (cold Turn 1): poisoned catalog fails before tool activity.
          if (workerId === 1) {
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: {
                type: "text",
                text: "\n⚠ failed to construct executor: unknown model key MODEL_PLACEHOLDER_M533: model not found\n",
              },
            });
            return { stopReason: "end_turn" };
          }

          // Worker 2: Turn 1 runs bridged bash, then poisoned mid-turn refresh drops MODEL_PLACEHOLDER_M533.
          if (workerId === 2) {
            if (seenPrompts.filter((p) => p.workerId === 2).length === 1) {
              opts?.onUpdate?.({
                sessionUpdate: "tool_call",
                toolCallId: "tc-stale-bash",
                name: "pi__bash",
                title: "pi__bash",
                status: "in_progress",
              });
              const res = await fetch(bridge.url!, {
                method: "POST",
                headers: {
                  "content-type": "application/json",
                  "x-pi-bridge-token": "tok-stale",
                },
                body: JSON.stringify({
                  jsonrpc: "2.0",
                  id: 1,
                  method: "tools/call",
                  params: { name: "pi__bash", arguments: { command: "pwd" } },
                }),
              });
              await res.json();
              opts?.onUpdate?.({
                sessionUpdate: "tool_call_update",
                toolCallId: "tc-stale-bash",
                status: "completed",
              });
              opts?.onUpdate?.({
                sessionUpdate: "agent_message_chunk",
                content: {
                  type: "text",
                  text: "\n⚠ agent executor error: generating and executing: unknown model key MODEL_PLACEHOLDER_M533: model not found\n",
                },
              });
              return { stopReason: "end_turn" };
            }
          }

          // Worker 3: resumes Turn 1 continuation cleanly, then fails on Turn 2, then refuses non-placeholder error?
          // Keep Worker 3 failing on Turn 2 with MODEL_PLACEHOLDER_M533 so Worker 4 recovers Turn 2 and verifies non-placeholder error.
          if (workerId === 3) {
            const w3Prompts = seenPrompts.filter((p) => p.workerId === 3).length;
            if (w3Prompts === 1) {
              opts?.onUpdate?.({
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: "Turn 1 recovered after tool." },
              });
              return { stopReason: "end_turn" };
            }
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: {
                type: "text",
                text: "\n⚠ failed to construct executor: unknown model key MODEL_PLACEHOLDER_M533: model not found\n",
              },
            });
            return { stopReason: "end_turn" };
          }

          // Worker 4: recovers Turn 2, and on Turn 3 emits a non-placeholder executor error (fail-fast, no dispose).
          if (workerId === 4) {
            const w4Prompts = seenPrompts.filter((p) => p.workerId === 4).length;
            if (w4Prompts === 1) {
              opts?.onUpdate?.({
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: "Turn 2 recovered." },
              });
              return { stopReason: "end_turn" };
            }
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: {
                type: "text",
                text: "\n⚠ failed to construct executor: permission denied\n",
              },
            });
            return { stopReason: "end_turn" };
          }

          return { stopReason: "end_turn" };
        },
        async dispose() {
          alive = false;
          workerEvents.push({ workerId, event: "dispose" });
        },
      };
    },
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-stale-catalog",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    // 1. Cold Turn 1 fails with MODEL_PLACEHOLDER_M533 -> retryable + disposes worker 1.
    let messages: unknown[] = [{ role: "user", content: "hello", timestamp: 1 }];
    const coldFail = await streamSimple(testModel(), makeTranscript(messages), {
      sessionId: "pi-stale-catalog",
    }).result();
    assert.equal(coldFail.stopReason, "error");
    assert.equal(isRetryableAssistantError(coldFail), true);
    assert.match(
      coldFail.errorMessage ?? "",
      /Upstream provider returned an error: failed to construct executor: unknown model key MODEL_PLACEHOLDER_M533/,
    );
    await new Promise((r) => setTimeout(r, 10));
    assert.ok(workerEvents.some((e) => e.workerId === 1 && e.event === "dispose"));

    // 2. Retry spawns worker 2 with fresh newSession (not resumeSession), runs tool, then fails mid-turn.
    const wave1 = await streamSimple(testModel(), makeTranscript(messages), {
      sessionId: "pi-stale-catalog",
    }).result();
    assert.equal(wave1.stopReason, "toolUse");
    assert.ok(workerEvents.some((e) => e.workerId === 2 && e.event === "newSession"));
    assert.equal(
      workerEvents.some((e) => e.workerId === 2 && e.event.startsWith("resumeSession:")),
      false,
    );
    const bashCall = wave1.content.find((b) => b.type === "toolCall");
    assert.ok(bashCall && bashCall.type === "toolCall");

    messages = [
      ...messages,
      wave1,
      {
        role: "toolResult",
        toolCallId: bashCall.id,
        toolName: "bash",
        content: [{ type: "text", text: "/work" }],
        isError: false,
        timestamp: 2,
      },
    ];

    const midTurnFail = await streamSimple(testModel(), makeTranscript(messages), {
      sessionId: "pi-stale-catalog",
    }).result();
    assert.equal(midTurnFail.stopReason, "error");
    assert.equal(isRetryableAssistantError(midTurnFail), true);
    assert.match(
      midTurnFail.errorMessage ?? "",
      /Upstream provider returned an error: agent executor error: generating and executing: unknown model key MODEL_PLACEHOLDER_M533/,
    );
    await new Promise((r) => setTimeout(r, 10));
    assert.ok(workerEvents.some((e) => e.workerId === 2 && e.event === "dispose"));

    // 3. Retry after tool spawns worker 3, resumes stale-sess-2, and sends RETRY_AFTER_TOOL_CONTINUATION_PROMPT.
    const wave2Retry = await streamSimple(testModel(), makeTranscript(messages), {
      sessionId: "pi-stale-catalog",
    }).result();
    assert.equal(wave2Retry.stopReason, "stop");
    assert.deepEqual(wave2Retry.content, [{ type: "text", text: "Turn 1 recovered after tool." }]);
    assert.ok(
      workerEvents.some((e) => e.workerId === 3 && e.event === "resumeSession:stale-sess-2"),
    );
    const w3Prompt1 = seenPrompts.find((p) => p.workerId === 3);
    assert.deepEqual(w3Prompt1?.blocks, [
      { type: "text", text: RETRY_AFTER_TOOL_CONTINUATION_PROMPT },
    ]);

    // 4. Turn 2 fails on worker 3 with failed to construct executor -> disposes worker 3; worker 4 resumes and succeeds.
    const turn2Messages = [
      ...messages,
      wave2Retry,
      { role: "user", content: "continue step 2", timestamp: 3 },
    ];
    const turn2Fail = await streamSimple(testModel(), makeTranscript(turn2Messages), {
      sessionId: "pi-stale-catalog",
    }).result();
    assert.equal(turn2Fail.stopReason, "error");
    assert.equal(isRetryableAssistantError(turn2Fail), true);
    await new Promise((r) => setTimeout(r, 10));
    assert.ok(workerEvents.some((e) => e.workerId === 3 && e.event === "dispose"));

    const turn2Retry = await streamSimple(testModel(), makeTranscript(turn2Messages), {
      sessionId: "pi-stale-catalog",
    }).result();
    assert.equal(turn2Retry.stopReason, "stop");
    assert.deepEqual(turn2Retry.content, [{ type: "text", text: "Turn 2 recovered." }]);
    assert.ok(
      workerEvents.some((e) => e.workerId === 4 && e.event === "resumeSession:stale-sess-2"),
    );

    // 5. Non-placeholder executor error fails cleanly without retryable wrapper or worker disposal.
    const turn3Messages = [
      ...turn2Messages,
      turn2Retry,
      { role: "user", content: "step 3", timestamp: 4 },
    ];
    const nonPlaceholderFail = await streamSimple(testModel(), makeTranscript(turn3Messages), {
      sessionId: "pi-stale-catalog",
    }).result();
    assert.equal(nonPlaceholderFail.stopReason, "error");
    assert.equal(isRetryableAssistantError(nonPlaceholderFail), false);
    assert.equal(
      nonPlaceholderFail.errorMessage,
      "failed to construct executor: permission denied",
    );
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(
      workerEvents.some((e) => e.workerId === 4 && e.event === "dispose"),
      false,
    );
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("runtime recovers -32002 on setConfigOption and fails fast on -32602", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-32002-cfg-"));
  let spawnCount = 0;
  let newCount = 0;
  let resumeBehavior: "ok" | "fail" = "ok";
  let setConfigCount = 0;
  let failConfigCode: number | undefined;
  const prompts: Array<{ sessionId: string; text: string }> = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: () => {
      spawnCount += 1;
      const client: AgyAcpClientLike = {
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          newCount += 1;
          return {
            sessionId: `sess-new-${newCount}`,
            configOptions: [
              { id: "mode", category: "mode", type: "select", currentValue: "default" },
              { id: "model", category: "model", type: "select", currentValue: "gemini-4-hydrogen" },
              {
                id: "thought_level",
                category: "thought_level",
                type: "select",
                currentValue: "high",
                options: [
                  { value: "low", name: "Low" },
                  { value: "high", name: "High" },
                ],
              },
            ],
          };
        },
        async resumeSession(opts) {
          if (resumeBehavior === "fail") {
            throw Object.assign(new Error(`Session not found: ${opts.sessionId} (code -32002)`), {
              code: ACP_SESSION_NOT_FOUND_CODE,
            });
          }
          return {
            sessionId: opts.sessionId,
            configOptions: [
              { id: "mode", category: "mode", type: "select", currentValue: "default" },
              { id: "model", category: "model", type: "select", currentValue: "gemini-4-hydrogen" },
              {
                id: "thought_level",
                category: "thought_level",
                type: "select",
                currentValue: "high",
                options: [
                  { value: "low", name: "Low" },
                  { value: "high", name: "High" },
                ],
              },
            ],
          };
        },
        async setConfigOption(_sid, configId, value) {
          setConfigCount += 1;
          if (failConfigCode !== undefined) {
            const code = failConfigCode;
            failConfigCode = undefined;
            throw Object.assign(new Error(`RPC error (code ${code})`), { code });
          }
          return {
            configOptions: [
              { id: "mode", category: "mode", type: "select", currentValue: "default" },
              { id: "model", category: "model", type: "select", currentValue: "gemini-4-hydrogen" },
              {
                id: "thought_level",
                category: "thought_level",
                type: "select",
                currentValue: configId === "thought_level" ? value : "high",
                options: [
                  { value: "low", name: "Low" },
                  { value: "high", name: "High" },
                ],
              },
            ],
          };
        },
        cancelSession() {},
        async prompt(sid, blocks, opts) {
          const text = blocks.map((b) => (b.type === "text" ? b.text : "[image]")).join("\n");
          prompts.push({ sessionId: sid, text });
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "ok" },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      };
      return client;
    },
  });

  try {
    const branchEntries: Array<{ type: string; customType?: string; data?: unknown }> = [];
    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-32002-cfg",
      getBranchEntries: () => branchEntries,
      replayStore: new AgyReplayStore(),
    });

    // Turn 1 creates sess-new-1.
    const t1 = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "first", timestamp: 1 }]),
    ).result();
    assert.equal(t1.stopReason, "stop");
    branchEntries.push({
      type: "custom",
      customType: AGY_STATE_ENTRY_TYPE,
      data: {
        version: 1,
        kind: "conversation",
        sessionId: "pi-32002-cfg",
        conversationId: "sess-new-1",
        cwd: "/work",
        turns: 1,
      },
    });

    // Turn 2 reuses cached sess-new-1, hits -32002 on setConfigOption -> recovers via resumeSession on same client.
    failConfigCode = ACP_SESSION_NOT_FOUND_CODE;
    resumeBehavior = "ok";
    const t2 = await streamSimple(
      testModel(),
      makeTranscript([
        { role: "user", content: "first", timestamp: 1 },
        t1,
        { role: "user", content: "second", timestamp: 2 },
      ]),
      { reasoning: "low" },
    ).result();
    assert.equal(t2.stopReason, "stop");
    assert.equal(spawnCount, 1);
    assert.equal(newCount, 1);
    assert.equal(prompts[1]?.sessionId, "sess-new-1");

    // Turn 3 hits -32002 on setConfigOption and resumeSession fails -> falls back to newSession + seeded prompt.
    failConfigCode = ACP_SESSION_NOT_FOUND_CODE;
    resumeBehavior = "fail";
    const t3 = await streamSimple(
      testModel(),
      makeTranscript([
        { role: "user", content: "first", timestamp: 1 },
        t1,
        { role: "user", content: "second", timestamp: 2 },
        t2,
        { role: "user", content: "third", timestamp: 3 },
      ]),
      { reasoning: "high" },
    ).result();
    assert.equal(t3.stopReason, "stop");
    assert.equal(spawnCount, 1);
    assert.equal(newCount, 2);
    assert.equal(prompts[2]?.sessionId, "sess-new-2");
    assert.match(prompts[2]?.text ?? "", /<conversation_history>/);

    // Turn 4 hits -32602 (invalid params) -> does NOT reopen or retry config.
    failConfigCode = -32602;
    const setBefore = setConfigCount;
    const t4 = await streamSimple(
      testModel(),
      makeTranscript([
        { role: "user", content: "first", timestamp: 1 },
        t3,
        { role: "user", content: "fourth", timestamp: 4 },
      ]),
      { reasoning: "low" },
    ).result();
    assert.equal(t4.stopReason, "error");
    assert.equal(setConfigCount, setBefore + 1);
    assert.equal(newCount, 2);
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("runtime recovers -32002 on session/prompt before first response without killing healthy ACP server", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-32002-prompt-"));
  let spawnCount = 0;
  let disposeCount = 0;
  let resumeCount = 0;
  let failNextPrompt = false;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: () => {
      spawnCount += 1;
      const client: AgyAcpClientLike = {
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: "sess-prompt-1" };
        },
        async resumeSession(opts) {
          resumeCount += 1;
          return { sessionId: opts.sessionId };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          if (failNextPrompt) {
            failNextPrompt = false;
            throw Object.assign(new Error("Session not found: sess-prompt-1 (code -32002)"), {
              code: ACP_SESSION_NOT_FOUND_CODE,
            });
          }
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "recovered" },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {
          disposeCount += 1;
        },
      };
      return client;
    },
  });

  try {
    const branchEntries: Array<{ type: string; customType?: string; data?: unknown }> = [];
    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-32002-prompt",
      getBranchEntries: () => branchEntries,
      replayStore: new AgyReplayStore(),
    });

    const t1 = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "turn 1", timestamp: 1 }]),
    ).result();
    assert.equal(t1.stopReason, "stop");
    branchEntries.push({
      type: "custom",
      customType: AGY_STATE_ENTRY_TYPE,
      data: {
        version: 1,
        kind: "conversation",
        sessionId: "pi-32002-prompt",
        conversationId: "sess-prompt-1",
        cwd: "/work",
        turns: 1,
      },
    });

    // Simulate missing/evicted session while single-process ACP server remains alive.
    failNextPrompt = true;
    const failedTurn = await streamSimple(
      testModel(),
      makeTranscript([
        { role: "user", content: "turn 1", timestamp: 1 },
        t1,
        { role: "user", content: "turn 2", timestamp: 2 },
      ]),
    ).result();
    assert.equal(failedTurn.stopReason, "error");
    assert.equal(isRetryableAssistantError(failedTurn), true);
    assert.match(failedTurn.errorMessage ?? "", /Upstream provider returned an error:.*-32002/);
    assert.equal(disposeCount, 0);
    assert.equal(runtime.isConnected, true);

    // Retry resumes on the same warm ACP server and succeeds.
    const retriedTurn = await streamSimple(
      testModel(),
      makeTranscript([
        { role: "user", content: "turn 1", timestamp: 1 },
        t1,
        { role: "user", content: "turn 2", timestamp: 2 },
      ]),
    ).result();
    assert.equal(retriedTurn.stopReason, "stop");
    assert.equal(spawnCount, 1);
    assert.equal(resumeCount, 1);
    assert.equal(disposeCount, 0);
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("mid-turn HTTP 403 action-link and AI credits banners fail non-retryably with preserved links", async () => {
  // 1. Mid-turn HTTP 403 ToS/appeal banner after a bridged tool wave.
  {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-403-agents-"));
    const bridge = new AgyPiBridge("pi-403-banner");
    bridge.setToolSource(() => [{ name: "read", description: "read", parameters: {} }]);
    bridge.refreshTools();
    await bridge.start();

    const appealUrl = "https://support.google.com/accounts/contact/suspended?id=abc123";
    const banner403 = `\n⚠ Your account is blocked due to a Terms of Service violation.\n\nSubmit an appeal: ${appealUrl}\n`;

    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      bridge,
      getToolMode: () => "pi",
      ensureBridge: async () => true,
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: "agy-403-sess" };
        },
        async resumeSession() {
          return { sessionId: "agy-403-sess" };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          opts?.onUpdate?.({ sessionUpdate: "usage_update", used: 12_000, size: 1_048_576 });
          await fetch(bridge.url!, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 1,
              method: "tools/call",
              params: { name: "pi__read", arguments: { path: "note.txt" } },
            }),
          });
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: banner403 },
          });
          return {
            stopReason: "end_turn",
            usage: { inputTokens: 8_000, outputTokens: 1_200, totalTokens: 9_200 },
          };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-403-banner",
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });

    try {
      let messages: unknown[] = [{ role: "user", content: "check", timestamp: 1 }];
      const wave1 = streamSimple(testModel(), makeTranscript(messages));
      const msg1 = await wave1.result();
      assert.equal(msg1.stopReason, "toolUse");
      const toolCall = msg1.content.find((b) => b.type === "toolCall");
      assert.ok(toolCall && toolCall.type === "toolCall");

      messages = [
        ...messages,
        msg1,
        {
          role: "toolResult",
          toolCallId: toolCall.id,
          toolName: "read",
          content: [{ type: "text", text: "ok" }],
          isError: false,
          timestamp: 2,
        },
      ];

      const wave2 = streamSimple(testModel(), makeTranscript(messages));
      const msg2 = await wave2.result();
      assert.equal(msg2.stopReason, "error");
      assert.equal(msg2.usage.totalTokens, 0);
      assert.equal(isRetryableAssistantError(msg2), false);
      assert.match(msg2.errorMessage ?? "", /Terms of Service violation/);
      assert.ok(msg2.errorMessage?.includes(appealUrl));
    } finally {
      await runtime.dispose();
      await bridge.close();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }

  // 2. AI credits balance exhaustion banner maps to non-retryable quota exceeded error.
  {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-credits-agents-"));
    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      getToolMode: () => "native",
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: "agy-credits-sess" };
        },
        async resumeSession() {
          return { sessionId: "agy-credits-sess" };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: {
              type: "text",
              text: "\n⚠ Your AI credits balance is too low to continue.\n",
            },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-credits-banner",
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });

    try {
      const msg = await streamSimple(
        testModel(),
        makeTranscript([{ role: "user", content: "hello", timestamp: 1 }]),
      ).result();
      assert.equal(msg.stopReason, "error");
      assert.equal(isRetryableAssistantError(msg), false);
      assert.match(msg.errorMessage ?? "", /quota exceeded/i);
      assert.equal(runtime.lastQuotaError, "Your AI credits balance is too low to continue.");
    } finally {
      await runtime.dispose();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }
});

test("rolling 5-hour usage limit banners (including wrapped code 429) fail non-retryably as quota errors", async () => {
  // 1. Mid-turn wrapped code 429 5-hour third-party usage limit banner after a bridged tool wave.
  {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-5h-wrapped-agents-"));
    const bridge = new AgyPiBridge("pi-5h-wrapped-banner");
    bridge.setToolSource(() => [{ name: "read", description: "read", parameters: {} }]);
    bridge.refreshTools();
    await bridge.start();

    const wrappedMessage =
      "Our servers are experiencing high traffic right now, please try again in a minute. (RESOURCE_EXHAUSTED (code 429): 5-hour third-party usage limit reached)";

    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      bridge,
      getToolMode: () => "pi",
      ensureBridge: async () => true,
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: "agy-5h-wrapped-sess" };
        },
        async resumeSession() {
          return { sessionId: "agy-5h-wrapped-sess" };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          opts?.onUpdate?.({ sessionUpdate: "usage_update", used: 12_000, size: 1_048_576 });
          await fetch(bridge.url!, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 1,
              method: "tools/call",
              params: { name: "pi__read", arguments: { path: "note.txt" } },
            }),
          });
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: `\n⚠ ${wrappedMessage}\n` },
          });
          return {
            stopReason: "end_turn",
            usage: { inputTokens: 8_000, outputTokens: 1_200, totalTokens: 9_200 },
          };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-5h-wrapped-banner",
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });

    try {
      let messages: unknown[] = [{ role: "user", content: "check", timestamp: 1 }];
      const wave1 = streamSimple(testModel(), makeTranscript(messages));
      const msg1 = await wave1.result();
      assert.equal(msg1.stopReason, "toolUse");
      const toolCall = msg1.content.find((b) => b.type === "toolCall");
      assert.ok(toolCall && toolCall.type === "toolCall");

      messages = [
        ...messages,
        msg1,
        {
          role: "toolResult",
          toolCallId: toolCall.id,
          toolName: "read",
          content: [{ type: "text", text: "ok" }],
          isError: false,
          timestamp: 2,
        },
      ];

      const wave2 = streamSimple(testModel(), makeTranscript(messages));
      const msg2 = await wave2.result();
      assert.equal(msg2.stopReason, "error");
      assert.equal(msg2.usage.totalTokens, 0);
      assert.equal(isRetryableAssistantError(msg2), false);
      assert.match(msg2.errorMessage ?? "", /quota exceeded/i);
      assert.match(msg2.errorMessage ?? "", /5-hour third-party usage limit reached/i);
      assert.equal(runtime.lastQuotaError, wrappedMessage);
    } finally {
      await runtime.dispose();
      await bridge.close();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }

  // 2. Cold turn standalone 5-hour usage limit banner in native mode.
  {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-5h-cold-agents-"));
    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      getToolMode: () => "native",
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: "agy-5h-cold-sess" };
        },
        async resumeSession() {
          return { sessionId: "agy-5h-cold-sess" };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: {
              type: "text",
              text: "\n⚠ 5-hour usage limit reached\n",
            },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-5h-cold-banner",
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });

    try {
      const msg = await streamSimple(
        testModel(),
        makeTranscript([{ role: "user", content: "hello", timestamp: 1 }]),
      ).result();
      assert.equal(msg.stopReason, "error");
      assert.equal(isRetryableAssistantError(msg), false);
      assert.match(msg.errorMessage ?? "", /quota exceeded/i);
      assert.equal(runtime.lastQuotaError, "5-hour usage limit reached");
    } finally {
      await runtime.dispose();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }
});

test("up-front -32602 prompt validation error preserves warm single-process ACP client and recovers on next valid prompt", async () => {
  // 1. Cold Turn 1 + established Turn 2 with alive client: -32602 fails fast without disposing client.
  {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-32602-alive-"));
    let spawnCount = 0;
    let newCount = 0;
    let disposeCount = 0;
    let rejectNextPrompt = true;
    const promptSessions: string[] = [];

    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      getToolMode: () => "native",
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      createClient: () => {
        spawnCount += 1;
        return {
          isAlive: true,
          async initialize() {
            return { protocolVersion: 1 };
          },
          async newSession() {
            newCount += 1;
            return { sessionId: `sess-32602-${newCount}` };
          },
          async resumeSession(opts) {
            return { sessionId: opts.sessionId };
          },
          async setConfigOption() {
            return {};
          },
          cancelSession() {},
          async prompt(sid, _blocks, opts) {
            promptSessions.push(sid);
            if (rejectNextPrompt) {
              rejectNextPrompt = false;
              throw Object.assign(
                new Error(
                  "Invalid prompt: prompt[0]: image: media exceeds 20MB limit (code -32602)",
                ),
                { code: ACP_INVALID_PARAMS_CODE },
              );
            }
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "ok-after-32602" },
            });
            return { stopReason: "end_turn" };
          },
          async dispose() {
            disposeCount += 1;
          },
        };
      },
    });

    try {
      const branchEntries: Array<{ type: string; customType?: string; data?: unknown }> = [];
      const streamSimple = createAntigravityStreamSimple({
        getRuntime: () => runtime,
        getSessionId: () => "pi-32602-alive",
        getBranchEntries: () => branchEntries,
        replayStore: new AgyReplayStore(),
      });
      const model = testModel();

      // Turn 1 (turns === 0) rejects up front with -32602.
      const t1 = await streamSimple(
        model,
        makeTranscript([{ role: "user", content: "oversized image", timestamp: 1 }]),
      ).result();
      assert.equal(t1.stopReason, "error");
      assert.equal(isRetryableAssistantError(t1), false);
      assert.equal(isContextOverflow(t1, model.contextWindow), false);
      assert.match(t1.errorMessage ?? "", /media exceeds 20MB limit \(code -32602\)/);
      assert.equal(disposeCount, 0);
      assert.equal(runtime.isConnected, true);

      // Next valid prompt reuses the same warm ACP client and open session.
      const t2 = await streamSimple(
        model,
        makeTranscript([{ role: "user", content: "valid prompt", timestamp: 2 }]),
      ).result();
      assert.equal(t2.stopReason, "stop");
      assert.equal(spawnCount, 1);
      assert.equal(newCount, 1);
      assert.equal(disposeCount, 0);
      assert.deepEqual(promptSessions, ["sess-32602-1", "sess-32602-1"]);

      // Established conversation (turns > 0) rejects with -32602, keeps client & session alive, and recovers.
      branchEntries.push({
        type: "custom",
        customType: AGY_STATE_ENTRY_TYPE,
        data: {
          version: 1,
          kind: "conversation",
          sessionId: "pi-32602-alive",
          conversationId: "sess-32602-1",
          cwd: "/work",
          turns: 1,
        },
      });
      rejectNextPrompt = true;
      const t3 = await streamSimple(
        model,
        makeTranscript([
          { role: "user", content: "valid prompt", timestamp: 2 },
          t2,
          { role: "user", content: "bad audio", timestamp: 3 },
        ]),
      ).result();
      assert.equal(t3.stopReason, "error");
      assert.equal(isRetryableAssistantError(t3), false);
      assert.equal(isContextOverflow(t3, model.contextWindow), false);
      assert.equal(disposeCount, 0);
      assert.equal(runtime.isConnected, true);

      const t4 = await streamSimple(
        model,
        makeTranscript([
          { role: "user", content: "valid prompt", timestamp: 2 },
          t2,
          { role: "user", content: "retry valid", timestamp: 4 },
        ]),
      ).result();
      assert.equal(t4.stopReason, "stop");
      assert.equal(spawnCount, 1);
      assert.equal(newCount, 1);
      assert.equal(disposeCount, 0);
      assert.deepEqual(promptSessions, [
        "sess-32602-1",
        "sess-32602-1",
        "sess-32602-1",
        "sess-32602-1",
      ]);
    } finally {
      await runtime.dispose();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }

  // 2. If client dies concurrently with -32602 (client.isAlive === false), dead client is disposed as usual.
  {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-32602-dead-"));
    let disposeCount = 0;
    let alive = true;

    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      getToolMode: () => "native",
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      createClient: () => ({
        get isAlive() {
          return alive;
        },
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: "sess-32602-dead" };
        },
        async resumeSession(opts) {
          return { sessionId: opts.sessionId };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt() {
          alive = false;
          throw Object.assign(new Error("Invalid prompt (code -32602)"), {
            code: ACP_INVALID_PARAMS_CODE,
          });
        },
        async dispose() {
          disposeCount += 1;
        },
      }),
    });

    try {
      const streamSimple = createAntigravityStreamSimple({
        getRuntime: () => runtime,
        getSessionId: () => "pi-32602-dead",
        getBranchEntries: () => [],
        replayStore: new AgyReplayStore(),
      });
      const res = await streamSimple(
        testModel(),
        makeTranscript([{ role: "user", content: "bad", timestamp: 1 }]),
      ).result();
      assert.equal(res.stopReason, "error");
      assert.equal(disposeCount, 1);
      assert.equal(runtime.isConnected, false);
    } finally {
      await runtime.dispose();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }
});

test("streamSimple emits stopReason pending on start and runtime classifies agy banners for Pi autoRetry", async () => {
  const cases = [
    {
      banner:
        "⚠ Our servers are experiencing high traffic right now, please try again in a minute.",
      retryable: true,
      match: /Upstream provider returned an error:.*experiencing high traffic right now/,
    },
    {
      banner: "⚠ There was a network issue connecting to the server, please try again.",
      retryable: true,
      match: /Upstream provider returned an error:.*network issue/,
    },
    {
      banner: "⚠ Agent execution terminated due to error.",
      retryable: false,
      match: /Antigravity agent execution stopped due to an error\./,
    },
    {
      banner: "⚠ Authentication expired. Please log back in.",
      retryable: false,
      match: /agy login/,
    },
    {
      banner: "⚠ The requested model was not found, or your project does not have access to it.",
      retryable: false,
      match: /\/agy-models/,
    },
  ];

  for (const item of cases) {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-classify-"));
    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      getToolMode: () => "native",
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: "sess-classify" };
        },
        async resumeSession() {
          return { sessionId: "sess-classify" };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: item.banner },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-classify",
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });

    try {
      const stream = streamSimple(
        testModel(),
        makeTranscript([{ role: "user", content: "hi", timestamp: 1 }]),
      );
      let startStopReason: string | undefined;
      for await (const ev of stream) {
        if (ev.type === "start") {
          startStopReason = ev.partial.stopReason;
        }
      }
      assert.equal(startStopReason, "pending");
      const msg = await stream.result();
      assert.equal(msg.stopReason, "error");
      assert.equal(isRetryableAssistantError(msg), item.retryable, item.banner);
      assert.match(msg.errorMessage ?? "", item.match);
    } finally {
      await runtime.dispose();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }
});

test("agy 1.5.28 NON_RETRYABLE_QUOTA_EXCEEDED fails as non-retryable AgyQuotaError even with code 429", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-nonretryable-quota-"));
  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "quota-429-sess" };
      },
      async resumeSession(opts) {
        return { sessionId: opts.sessionId };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {},
      async prompt(_sid, _blocks, opts) {
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: {
            type: "text",
            text: "⚠ NON_RETRYABLE_QUOTA_EXCEEDED (code 429): Request denied due to account limit.",
          },
        });
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-quota-429",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    const msg = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "hi", timestamp: 1 }]),
    ).result();
    assert.equal(msg.stopReason, "error");
    assert.match(
      msg.errorMessage ?? "",
      /^Antigravity quota exceeded: NON_RETRYABLE_QUOTA_EXCEEDED \(code 429\)/,
    );
    assert.match(runtime.lastQuotaError ?? "", /NON_RETRYABLE_QUOTA_EXCEEDED/);
    assert.equal(isRetryableAssistantError(msg), false);
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});
