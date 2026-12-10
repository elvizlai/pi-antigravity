import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  type Api,
  isContextOverflow,
  isRetryableAssistantError,
  type Model,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import antigravityExtension, { createAntigravityExtension } from "../index.ts";
import {
  ACP_INVALID_PARAMS_CODE,
  ACP_SESSION_NOT_FOUND_CODE,
  type AcpHttpMcpServer,
  AcpRequestStallError,
} from "../src/acp/client.ts";
import {
  HINDSIGHT_DISABLE_HOOKS_ENV,
  hasHostHindsightTools,
  resolveAgyChildEnv,
} from "../src/bridge/agent-files.ts";
import { AgyPiBridge } from "../src/bridge/server.ts";
import {
  BACKGROUND_ACP_TOOL_MESSAGE,
  MAX_AGY_PROMPT_BYTES,
  RETRY_AFTER_TOOL_CONTINUATION_PROMPT,
} from "../src/provider/prompt.ts";
import {
  type AgyAcpClientLike,
  AgyFirstResponseTimeoutError,
  AgyQuotaError,
  AgyRuntime,
  DEFAULT_FIRST_RESPONSE_TIMEOUT_MS,
} from "../src/provider/runtime.ts";
import { AGY_STATE_ENTRY_TYPE, type AgyConversationState } from "../src/provider/state.ts";
import { createAntigravityStreamSimple, toPiUsage } from "../src/provider/stream.ts";
import { AgyReplayStore } from "../src/provider/turn.ts";
import { assertDeltasMatchPartial } from "./delta-replay.ts";

function testModel(): Model<Api> {
  return {
    id: "gemini-4-hydrogen",
    name: "Gemini 4 Hydrogen",
    api: "antigravity-acp",
    provider: "antigravity",
    baseUrl: "acp://agy",
    reasoning: true,
    input: ["text", "image"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 1_000_000,
    maxTokens: 65_536,
  };
}

function makeTranscript(messages: unknown[]): TranscriptContext {
  return { messages } as unknown as TranscriptContext;
}

test("AgyRuntime reuses session, falls back from missing resume to newSession, and orders mode -> model -> thought_level", async () => {
  const calls: string[] = [];
  const seenMcpServers: Array<{ method: string; mcpServers: readonly AcpHttpMcpServer[] }> = [];
  let resumeAttempts = 0;
  let currentMode = "default";
  let desiredExecutionMode: "default" | "plan" = "plan";
  let currentModel = "other";
  let currentThought = "low";

  const snapshotConfig = () => [
    {
      id: "mode",
      category: "mode",
      type: "select",
      currentValue: currentMode,
      options: [
        { value: "default", name: "Default" },
        { value: "plan", name: "Plan" },
      ],
    },
    { id: "model", category: "model", type: "select", currentValue: currentModel },
    {
      id: "thought_level",
      category: "thought_level",
      type: "select",
      currentValue: currentThought,
      options: [
        { value: "low", name: "Low" },
        { value: "high", name: "High" },
      ],
    },
  ];

  const client: AgyAcpClientLike = {
    isAlive: true,
    async initialize() {
      calls.push("initialize");
      return { protocolVersion: 1 };
    },
    async newSession(opts) {
      calls.push("newSession");
      seenMcpServers.push({ method: "newSession", mcpServers: opts.mcpServers ?? [] });
      return {
        sessionId: "acp-fresh",
        configOptions: snapshotConfig(),
      };
    },
    async resumeSession(opts) {
      resumeAttempts += 1;
      calls.push("resumeSession");
      seenMcpServers.push({ method: "resumeSession", mcpServers: opts.mcpServers ?? [] });
      throw new Error("missing session");
    },
    async setConfigOption(_sid, configId, value) {
      calls.push(`set:${configId}=${value}`);
      if (configId === "mode") currentMode = value;
      if (configId === "model") currentModel = value;
      if (configId === "thought_level") currentThought = value;
      return { configOptions: snapshotConfig() };
    },
    cancelSession() {},
    async prompt(_sid, _blocks, opts) {
      opts?.onUpdate?.({
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: "ok" },
      });
      return {
        stopReason: "end_turn",
        usage: { inputTokens: 10, outputTokens: 2, totalTokens: 12 },
      };
    },
    async dispose() {},
  };

  const persisted: AgyConversationState[] = [];
  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    getExecutionMode: () => "plan",
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => client,
    onPersistedState: (s) => persisted.push(s),
  });

  const replayStore = new AgyReplayStore();
  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-s1",
    getBranchEntries: () => [
      {
        type: "custom",
        customType: AGY_STATE_ENTRY_TYPE,
        data: {
          version: 1,
          kind: "conversation",
          sessionId: "pi-s1",
          conversationId: "stale-acp",
          cwd: "/work",
          turns: 1,
        },
      },
    ],
    getExecutionMode: () => desiredExecutionMode,
    replayStore,
  });

  const s1 = streamSimple(
    testModel(),
    makeTranscript([{ role: "user", content: "hi", timestamp: 1 }]),
    { reasoning: "high" },
  );
  const events1 = [];
  for await (const ev of s1) events1.push(ev);
  assertDeltasMatchPartial(events1);
  assert.equal(resumeAttempts, 1);
  assert.deepEqual(seenMcpServers, [
    { method: "resumeSession", mcpServers: [] },
    { method: "newSession", mcpServers: [] },
  ]);
  assert.deepEqual(calls, [
    "initialize",
    "resumeSession",
    "newSession",
    "set:mode=plan",
    "set:model=gemini-4-hydrogen",
    "set:thought_level=high",
  ]);
  assert.equal(persisted[0]?.conversationId, "acp-fresh");

  // Second turn switches back to default (`/agy-plan off`) on the existing ACP session.
  desiredExecutionMode = "default";
  const s2 = streamSimple(
    testModel(),
    makeTranscript([{ role: "user", content: "next", timestamp: 2 }]),
    { reasoning: "high" },
  );
  const res2 = await s2.result();
  assert.equal(res2.stopReason, "stop");
  assert.equal(calls.filter((c) => c === "newSession").length, 1);
  assert.equal(currentMode, "default");
  assert.ok(calls.includes("set:mode=default"));
  await runtime.dispose();
});

test("first-response stall timeout cancels/disposes hung worker and lets Pi autoRetry recover on fresh worker", async () => {
  let spawnCount = 0;
  let cancelCount = 0;
  let disposeCount = 0;
  const seenEnvs: Array<NodeJS.ProcessEnv | undefined> = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    firstResponseTimeoutMs: 40,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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

test("bridged MCP tool call suspends wave and resumes seamlessly when Pi toolResult returns", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-rt-agents-"));
  const bridge = new AgyPiBridge("pi-wave");
  bridge.setToolSource(() => [{ name: "read", description: "read", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();
  let seenNewMcp: readonly AcpHttpMcpServer[] | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-test",
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession(opts) {
        seenNewMcp = opts.mcpServers;
        return { sessionId: "bridge-sess" };
      },
      async resumeSession() {
        return { sessionId: "bridge-sess" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {},
      async prompt(_sid, _blocks, opts) {
        opts?.onUpdate?.({
          sessionUpdate: "usage_update",
          used: 2771,
          size: 1_048_576,
        });
        // Call the real loopback HTTP bridge like agy does!
        const res = await fetch(bridge.url!, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            jsonrpc: "2.0",
            id: 1,
            method: "tools/call",
            params: { name: "pi__read", arguments: { path: "note.txt" } },
          }),
        });
        const json = (await res.json()) as {
          result: { content: Array<{ text: string }> };
        };
        opts?.onUpdate?.({
          sessionUpdate: "usage_update",
          used: 3016,
          size: 1_048_576,
        });
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: `read:${json.result.content[0]?.text}` },
        });
        return {
          stopReason: "end_turn",
          usage: {
            inputTokens: 7030,
            outputTokens: 250,
            cachedReadTokens: 1424,
            totalTokens: 8704,
          },
        };
      },
      async dispose() {},
    }),
  });

  const replayStore = new AgyReplayStore();
  let messages: unknown[] = [{ role: "user", content: "read note.txt", timestamp: 1 }];
  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-bridge-1",
    getBranchEntries: () => [],
    replayStore,
  });

  try {
    const wave1 = streamSimple(testModel(), makeTranscript(messages));
    const events1 = [];
    for await (const ev of wave1) events1.push(ev);
    assertDeltasMatchPartial(events1);
    const msg1 = await wave1.result();
    assert.equal(msg1.stopReason, "toolUse");
    assert.equal(msg1.usage.totalTokens, 2771);
    assert.equal(msg1.usage.output, 0);
    const toolCall = msg1.content.find((b) => b.type === "toolCall");
    assert.ok(toolCall && toolCall.type === "toolCall");
    assert.equal(toolCall.name, "read");

    // Simulate local Pi tool execution pause between waves (excluded from multi-wave LLM durationMs).
    await new Promise((r) => setTimeout(r, 80));

    messages = [
      ...messages,
      msg1,
      {
        role: "toolResult",
        toolCallId: toolCall.id,
        toolName: "read",
        content: [{ type: "text", text: "contents" }],
        isError: false,
        timestamp: 2,
      },
    ];

    const wave2 = streamSimple(testModel(), makeTranscript(messages));
    const events2 = [];
    for await (const ev of wave2) events2.push(ev);
    assertDeltasMatchPartial(events2);
    const msg2 = await wave2.result();
    assert.equal(msg2.stopReason, "stop");
    assert.equal(msg2.content[0]?.type === "text" ? msg2.content[0].text : "", "read:contents");
    assert.equal(msg2.usage.totalTokens, 3016);
    assert.equal(msg2.usage.input, 2436);
    assert.equal(msg2.usage.output, 87);
    assert.equal(msg2.usage.cacheRead, 493);
    assert.equal(msg2.usage.input + msg2.usage.cacheRead + msg2.usage.output, 3016);
    assert.equal(typeof msg2.durationMs, "number");
    assert.ok((msg2.durationMs ?? Number.POSITIVE_INFINITY) < 70);
    assert.deepEqual(seenNewMcp, [
      {
        type: "http",
        name: "pi-wave",
        url: bridge.url,
        headers: [{ name: "x-pi-bridge-token", value: "tok-test" }],
        _meta: { antigravity: { forceAllToolsEager: true } },
      },
    ]);
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("multi-step cumulative PromptResponse.usage scales to usage_update.used without triggering false silent overflow", async () => {
  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "scaled-usage-sess" };
      },
      async resumeSession() {
        return { sessionId: "scaled-usage-sess" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {},
      async prompt(_sid, _blocks, opts) {
        opts?.onUpdate?.({ sessionUpdate: "usage_update", used: 69_916, size: 1_048_576 });
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "done" },
        });
        return {
          stopReason: "end_turn",
          usage: {
            inputTokens: 101_108,
            outputTokens: 22_608,
            cachedReadTokens: 1_063_287,
            thoughtTokens: 6_619,
            totalTokens: 1_187_003,
          },
        };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-scaled-usage",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    const model = testModel();
    const s = streamSimple(
      model,
      makeTranscript([{ role: "user", content: "status", timestamp: 1 }]),
    );
    const msg = await s.result();
    assert.equal(msg.stopReason, "stop");
    assert.equal(msg.usage.totalTokens, 69_916);
    assert.equal(msg.usage.output, 1_332);
    assert.equal(msg.usage.reasoning, 390);
    assert.equal(msg.usage.cacheRead, 62_629);
    assert.equal(msg.usage.input, 5_955);
    assert.equal(msg.usage.input + msg.usage.cacheRead + msg.usage.output, 69_916);
    assert.equal(isContextOverflow(msg, 1_000_000), false);

    const singleStep = toPiUsage(
      {
        inputTokens: 3_113,
        cachedReadTokens: 4_662,
        outputTokens: 27,
        thoughtTokens: 10,
        totalTokens: 7_802,
      },
      model,
      7_802,
    );
    assert.equal(singleStep.input, 3_113);
    assert.equal(singleStep.cacheRead, 4_662);
    assert.equal(singleStep.output, 27);
    assert.equal(singleStep.reasoning, 10);
    assert.equal(singleStep.totalTokens, 7_802);

    const realOverflow = toPiUsage(
      {
        inputTokens: 150_000,
        cachedReadTokens: 1_900_000,
        outputTokens: 4_000,
        totalTokens: 2_054_000,
      },
      model,
      1_050_000,
    );
    assert.equal(isContextOverflow({ ...msg, usage: realOverflow }, 1_000_000), true);
  } finally {
    await runtime.dispose();
  }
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
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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

test("native wrapper tool replay store preserves output, explicit failures, and background tool status", async () => {
  const replayStore = new AgyReplayStore();
  const workingStatuses: Array<string | undefined> = [];
  let promptCalls = 0;
  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    onWorkingStatus: (msg) => workingStatuses.push(msg),
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "native-sess" };
      },
      async resumeSession() {
        return { sessionId: "native-sess" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {},
      async prompt(_sid, _blocks, opts) {
        promptCalls += 1;
        opts?.onUpdate?.({
          sessionUpdate: "tool_call",
          toolCallId: "n1",
          title: "Read a.txt",
          kind: "read",
          locations: [{ path: "a.txt" }],
          status: "in_progress",
          rawInput: { path: "a.txt" },
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call_update",
          toolCallId: "n1",
          status: "completed",
          content: [{ type: "content", content: { type: "text", text: "line1" } }],
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call",
          toolCallId: "f1",
          title: "Run bad-cmd",
          kind: "execute",
          status: "in_progress",
          rawInput: { cmd: "bad-cmd" },
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call_update",
          toolCallId: "f1",
          status: "failed",
          rawOutput: { error: "exit code 1" },
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call",
          toolCallId: "d1",
          title: "Run sleep 10",
          kind: "execute",
          status: "in_progress",
          rawInput: { cmd: "sleep 10" },
        });
        return {
          stopReason: "end_turn",
          usage: { inputTokens: 100, outputTokens: 20, totalTokens: 120 },
        };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-native-1",
    getBranchEntries: () => [],
    replayStore,
  });

  const messages: unknown[] = [{ role: "user", content: "go", timestamp: 1 }];
  const s = streamSimple(testModel(), makeTranscript(messages));
  const events = [];
  for await (const ev of s) events.push(ev);
  assertDeltasMatchPartial(events);
  const msg1 = await s.result();
  assert.equal(msg1.stopReason, "toolUse");
  assert.equal(
    msg1.content.some((b) => b.type === "text"),
    false,
  );
  const calls = msg1.content.filter((b) => b.type === "toolCall");
  assert.equal(calls.length, 3);
  assert.equal(replayStore.take(calls[0].id)?.output, "line1");
  assert.equal(replayStore.take(calls[1].id)?.error, "exit code 1");
  const bgRecorded = replayStore.take(calls[2].id);
  assert.equal(bgRecorded?.output, BACKGROUND_ACP_TOOL_MESSAGE);
  assert.equal(bgRecorded?.error, undefined);
  assert.equal(workingStatuses[0], "Read a.txt…");
  assert.ok(workingStatuses.includes("Run sleep 10…"));
  assert.equal(workingStatuses.at(-1), undefined);

  const followMessages = [
    ...messages,
    msg1,
    ...calls.map((call, idx) => ({
      role: "toolResult",
      toolCallId: call.id,
      toolName: "antigravity",
      content: [
        {
          type: "text",
          text: idx === 0 ? "line1" : idx === 1 ? "exit code 1" : BACKGROUND_ACP_TOOL_MESSAGE,
        },
      ],
      isError: idx === 1,
      timestamp: 2 + idx,
    })),
  ];
  const wave2 = streamSimple(testModel(), makeTranscript(followMessages));
  const events2 = [];
  for await (const ev of wave2) events2.push(ev);
  assertDeltasMatchPartial(events2);
  const msg2 = await wave2.result();
  assert.equal(promptCalls, 1);
  assert.equal(msg2.stopReason, "stop");
  assert.deepEqual(msg2.content, []);
  assert.equal(msg2.usage.totalTokens, 120);
  await runtime.dispose();
});

test("pending ACP tools settle naturally across turns while background tools flush before text and preserve same-turn completion", async () => {
  const replayStore = new AgyReplayStore();
  let promptCalls = 0;
  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "native-deferred-1" };
      },
      async resumeSession() {
        return { sessionId: "native-deferred-1" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {},
      async prompt(_sid, _blocks, opts) {
        promptCalls += 1;
        if (promptCalls === 1) {
          // Part A Turn 1: pending tool (ask_question) awaits follow-up user input.
          opts?.onUpdate?.({
            sessionUpdate: "tool_call",
            toolCallId: "q1",
            title: "Run ask_question",
            kind: "other",
            status: "in_progress",
            rawInput: { questions: [{ question: "Storage?" }] },
          });
          opts?.onUpdate?.({
            sessionUpdate: "tool_call_update",
            toolCallId: "q1",
            status: "pending",
          });
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "Question text?" },
          });
          return {
            stopReason: "end_turn",
            usage: { inputTokens: 100, outputTokens: 25, totalTokens: 125 },
          };
        }

        if (promptCalls === 2) {
          // Part A Turn 2: real completed update arrives for q1 when user answers.
          opts?.onUpdate?.({
            sessionUpdate: "tool_call_update",
            toolCallId: "q1",
            title: "Run ask_question",
            kind: "other",
            status: "completed",
          });
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "Agreed answer." },
          });
          return {
            stopReason: "end_turn",
            usage: { inputTokens: 120, outputTokens: 30, totalTokens: 150 },
          };
        }

        // Part B Turn 3: in_progress background tool flushes before interim text, then completes in the SAME turn.
        opts?.onUpdate?.({
          sessionUpdate: "tool_call",
          toolCallId: "bg1",
          title: "Run run_workflow",
          kind: "other",
          status: "in_progress",
          rawInput: { Description: "bg job" },
        });
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "Started in background." },
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call_update",
          toolCallId: "bg1",
          title: "Run run_workflow",
          kind: "other",
          status: "completed",
          content: [{ type: "content", content: { type: "text", text: "workflow result: 42" } }],
        });
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "Final: 42." },
        });
        return {
          stopReason: "end_turn",
          usage: { inputTokens: 140, outputTokens: 35, totalTokens: 175 },
        };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-deferred-1",
    getBranchEntries: () => [],
    replayStore,
  });

  // Part A Turn 1: pending ask_question is NOT materialized early; question text completes in 1 wave.
  const turn1Messages: unknown[] = [{ role: "user", content: "/grill-me", timestamp: 1 }];
  const t1 = streamSimple(testModel(), makeTranscript(turn1Messages));
  for await (const _ of t1) {
  }
  const msg1 = await t1.result();
  assert.equal(msg1.stopReason, "stop");
  assert.deepEqual(msg1.content, [{ type: "text", text: "Question text?" }]);
  assert.equal(msg1.usage.totalTokens, 125);

  // Part A Turn 2: real completed event for ask_question renders once in Wave 1, reply in Wave 2.
  const turn2Messages: unknown[] = [
    ...turn1Messages,
    msg1,
    { role: "user", content: "1", timestamp: 2 },
  ];
  const t2w1 = streamSimple(testModel(), makeTranscript(turn2Messages));
  for await (const _ of t2w1) {
  }
  const msg2w1 = await t2w1.result();
  assert.equal(msg2w1.stopReason, "toolUse");
  const t2Calls = msg2w1.content.filter((b) => b.type === "toolCall");
  assert.equal(t2Calls.length, 1);
  assert.equal(t2Calls[0].arguments.tool, "Run ask_question");

  const t2Follow = [
    ...turn2Messages,
    msg2w1,
    {
      role: "toolResult",
      toolCallId: t2Calls[0].id,
      toolName: "antigravity",
      content: [{ type: "text", text: "" }],
      isError: false,
      timestamp: 3,
    },
  ];
  const t2w2 = streamSimple(testModel(), makeTranscript(t2Follow));
  for await (const _ of t2w2) {
  }
  const msg2w2 = await t2w2.result();
  assert.equal(msg2w2.stopReason, "stop");
  assert.deepEqual(msg2w2.content, [{ type: "text", text: "Agreed answer." }]);

  // Part B Turn 3: background tool flushes before interim text, and real same-turn completion is NOT dropped.
  const turn3Messages: unknown[] = [
    ...t2Follow,
    msg2w2,
    { role: "user", content: "run bg", timestamp: 4 },
  ];
  const t3w1 = streamSimple(testModel(), makeTranscript(turn3Messages));
  for await (const _ of t3w1) {
  }
  const msg3w1 = await t3w1.result();
  assert.equal(msg3w1.stopReason, "toolUse");
  const t3w1Calls = msg3w1.content.filter((b) => b.type === "toolCall");
  assert.equal(t3w1Calls.length, 1);
  assert.equal(replayStore.take(t3w1Calls[0].id)?.output, BACKGROUND_ACP_TOOL_MESSAGE);

  const t3Follow1 = [
    ...turn3Messages,
    msg3w1,
    {
      role: "toolResult",
      toolCallId: t3w1Calls[0].id,
      toolName: "antigravity",
      content: [{ type: "text", text: BACKGROUND_ACP_TOOL_MESSAGE }],
      isError: false,
      timestamp: 5,
    },
  ];
  const t3w2 = streamSimple(testModel(), makeTranscript(t3Follow1));
  for await (const _ of t3w2) {
  }
  const msg3w2 = await t3w2.result();
  assert.equal(msg3w2.stopReason, "toolUse");
  assert.equal(
    msg3w2.content
      .filter((b) => b.type === "text")
      .map((b) => b.text)
      .join(""),
    "Started in background.",
  );
  const t3w2Calls = msg3w2.content.filter((b) => b.type === "toolCall");
  assert.equal(t3w2Calls.length, 1);
  assert.equal(replayStore.take(t3w2Calls[0].id)?.output, "workflow result: 42");

  const t3Follow2 = [
    ...t3Follow1,
    msg3w2,
    {
      role: "toolResult",
      toolCallId: t3w2Calls[0].id,
      toolName: "antigravity",
      content: [{ type: "text", text: "workflow result: 42" }],
      isError: false,
      timestamp: 6,
    },
  ];
  const t3w3 = streamSimple(testModel(), makeTranscript(t3Follow2));
  for await (const _ of t3w3) {
  }
  const msg3w3 = await t3w3.result();
  assert.equal(msg3w3.stopReason, "stop");
  assert.deepEqual(msg3w3.content, [{ type: "text", text: "Final: 42." }]);
  assert.equal(promptCalls, 3);
  await runtime.dispose();
});

test("native acp:agy multi-step tools split waves at thinking/text boundaries so final reply renders last", async () => {
  const replayStore = new AgyReplayStore();
  let promptCalls = 0;
  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "native-multi-wave" };
      },
      async resumeSession() {
        return { sessionId: "native-multi-wave" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {},
      async prompt(_sid, _blocks, opts) {
        promptCalls += 1;
        opts?.onUpdate?.({
          sessionUpdate: "agent_thought_chunk",
          content: { type: "text", text: "thinking_1" },
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call",
          toolCallId: "t1",
          title: "Run check 1",
          kind: "execute",
          status: "in_progress",
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call_update",
          toolCallId: "t1",
          status: "completed",
          content: [{ type: "content", content: { type: "text", text: "out1" } }],
        });
        opts?.onUpdate?.({
          sessionUpdate: "agent_thought_chunk",
          content: { type: "text", text: "thinking_2" },
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call",
          toolCallId: "t2",
          title: "Read file 2",
          kind: "read",
          status: "in_progress",
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call_update",
          toolCallId: "t2",
          status: "completed",
          content: [{ type: "content", content: { type: "text", text: "out2" } }],
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call",
          toolCallId: "t3",
          title: "Read file 3",
          kind: "read",
          status: "in_progress",
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call_update",
          toolCallId: "t3",
          status: "completed",
          content: [{ type: "content", content: { type: "text", text: "out3" } }],
        });
        opts?.onUpdate?.({
          sessionUpdate: "agent_thought_chunk",
          content: { type: "text", text: "thinking_3" },
        });
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "Final report" },
        });
        return {
          stopReason: "end_turn",
          usage: { inputTokens: 300, outputTokens: 50, totalTokens: 350 },
        };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-native-multi",
    getBranchEntries: () => [],
    replayStore,
  });

  try {
    let messages: unknown[] = [{ role: "user", content: "audit repo", timestamp: 1 }];

    const wave1 = streamSimple(testModel(), makeTranscript(messages));
    const events1 = [];
    for await (const ev of wave1) events1.push(ev);
    assertDeltasMatchPartial(events1);
    const msg1 = await wave1.result();
    assert.equal(msg1.stopReason, "toolUse");
    assert.equal(msg1.content.length, 2);
    assert.deepEqual(msg1.content[0], { type: "thinking", thinking: "thinking_1" });
    assert.equal(msg1.content[1]?.type, "toolCall");
    const call1 = msg1.content[1];
    assert.ok(call1?.type === "toolCall");
    assert.equal(replayStore.take(call1.id)?.output, "out1");

    messages = [
      ...messages,
      msg1,
      {
        role: "toolResult",
        toolCallId: call1.id,
        toolName: "antigravity",
        content: [{ type: "text", text: "out1" }],
        isError: false,
        timestamp: 2,
      },
    ];

    const wave2 = streamSimple(testModel(), makeTranscript(messages));
    const events2 = [];
    for await (const ev of wave2) events2.push(ev);
    assertDeltasMatchPartial(events2);
    const msg2 = await wave2.result();
    assert.equal(msg2.stopReason, "toolUse");
    assert.equal(msg2.content.length, 3);
    assert.deepEqual(msg2.content[0], { type: "thinking", thinking: "thinking_2" });
    const calls2 = msg2.content.filter((b) => b.type === "toolCall");
    assert.equal(calls2.length, 2);
    assert.equal(replayStore.take(calls2[0].id)?.output, "out2");
    assert.equal(replayStore.take(calls2[1].id)?.output, "out3");

    messages = [
      ...messages,
      msg2,
      ...calls2.map((call, idx) => ({
        role: "toolResult",
        toolCallId: call.id,
        toolName: "antigravity",
        content: [{ type: "text", text: idx === 0 ? "out2" : "out3" }],
        isError: false,
        timestamp: 3 + idx,
      })),
    ];

    const wave3 = streamSimple(testModel(), makeTranscript(messages));
    const events3 = [];
    for await (const ev of wave3) events3.push(ev);
    assertDeltasMatchPartial(events3);
    const msg3 = await wave3.result();
    assert.equal(promptCalls, 1);
    assert.equal(msg3.stopReason, "stop");
    assert.deepEqual(msg3.content, [
      { type: "thinking", thinking: "thinking_3" },
      { type: "text", text: "Final report" },
    ]);
    assert.equal(msg3.usage.totalTokens, 350);
  } finally {
    await runtime.dispose();
  }
});

test("warmupClient reuses warm process across invalidation and recycles single-process worker on MCP catalog change", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-warmup-agents-"));
  let spawnCount = 0;
  let sessionSeq = 0;
  const calls: string[] = [];
  const sessionMcpCalls: Array<{
    method: "newSession" | "resumeSession";
    mcpServers: readonly AcpHttpMcpServer[];
  }> = [];
  const bridge = new AgyPiBridge("pi-warmup-test");
  bridge.setToolSource(() => [{ name: "read", description: "read file", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  try {
    let aliveClient: { isAlive: boolean } | undefined;
    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      bridge,
      bridgeToken: "tok-warmup",
      getToolMode: () => "pi",
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
      createClient: () => {
        spawnCount += 1;
        const clientId = spawnCount;
        const client: AgyAcpClientLike & { isAlive: boolean } = {
          isAlive: true,
          async initialize() {
            calls.push(`init:${clientId}`);
            return { protocolVersion: 1 };
          },
          async newSession(opts) {
            sessionSeq += 1;
            const sid = `sess-${clientId}-${sessionSeq}`;
            calls.push(`new:${clientId}:${sid}`);
            sessionMcpCalls.push({ method: "newSession", mcpServers: opts.mcpServers ?? [] });
            return {
              sessionId: sid,
              configOptions: [
                {
                  id: "mode",
                  category: "mode",
                  type: "select",
                  currentValue: "default",
                  options: [
                    { value: "default", name: "Default" },
                    { value: "plan", name: "Plan" },
                  ],
                },
                {
                  id: "model",
                  category: "model",
                  type: "select",
                  currentValue: "gemini-4-hydrogen",
                },
              ],
            };
          },
          async resumeSession(opts) {
            const { sessionId } = opts;
            calls.push(`resume:${clientId}:${sessionId}`);
            sessionMcpCalls.push({
              method: "resumeSession",
              mcpServers: opts.mcpServers ?? [],
            });
            return {
              sessionId,
              configOptions: [
                {
                  id: "mode",
                  category: "mode",
                  type: "select",
                  currentValue: "default",
                  options: [
                    { value: "default", name: "Default" },
                    { value: "plan", name: "Plan" },
                  ],
                },
                {
                  id: "model",
                  category: "model",
                  type: "select",
                  currentValue: "gemini-4-hydrogen",
                },
              ],
            };
          },
          async setConfigOption(_sid: string, configId: string, value: string) {
            calls.push(`set:${clientId}:${configId}=${value}`);
            return { configOptions: [] };
          },
          cancelSession() {},
          async closeSession(sid) {
            calls.push(`close:${clientId}:${sid}`);
          },
          async prompt(
            _sid: string,
            _blocks: unknown,
            opts?: { onUpdate?: (u: Record<string, unknown>) => void },
          ) {
            calls.push(`prompt:${clientId}`);
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "hi" },
            });
            return {
              stopReason: "end_turn",
              usage: { inputTokens: 10, outputTokens: 2, totalTokens: 12 },
            };
          },
          async dispose() {
            client.isAlive = false;
            calls.push(`dispose:${clientId}`);
          },
        };
        aliveClient = client;
        return client;
      },
    });

    await runtime.warmupClient();
    assert.deepEqual(calls, ["init:1"]);

    calls.length = 0;
    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-warmup-1",
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });
    const wave1 = streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "hi", timestamp: 1 }]),
    );
    for await (const _ev of wave1) {
      // Drain stream events.
    }
    const msg1 = await wave1.result();
    assert.equal(msg1.stopReason, "stop");
    assert.deepEqual(calls, ["new:1:sess-1-1", "prompt:1"]);

    // Invalidating conversation with unchanged catalog reuses the same warm single-process client.
    calls.length = 0;
    await runtime.invalidateConversation();
    const wave2 = streamSimple(
      testModel(),
      makeTranscript([
        { role: "user", content: "hi", timestamp: 1 },
        { role: "assistant", content: [{ type: "text", text: "hi" }], timestamp: 2 },
        { role: "user", content: "again", timestamp: 3 },
      ]),
    );
    for await (const _ev of wave2) {
      // Drain stream events.
    }
    await wave2.result();
    assert.equal(spawnCount, 1);
    assert.deepEqual(calls, ["close:1:sess-1-1", "new:1:sess-1-2", "prompt:1"]);
    assert.equal(aliveClient?.isAlive, true);

    // Changing dynamic bridge tools bumps catalogRevision and recycles the single-process client so agy re-fetches tools/list.
    bridge.setDynamicTools([
      {
        name: "activate_skill",
        description: "load skill",
        parameters: { type: "object", properties: {} },
        handler: async () => ({ content: "ok", isError: false }),
      },
    ]);
    calls.length = 0;
    const wave3 = streamSimple(
      testModel(),
      makeTranscript([
        { role: "user", content: "hi", timestamp: 1 },
        { role: "assistant", content: [{ type: "text", text: "hi" }], timestamp: 2 },
        { role: "user", content: "again", timestamp: 3 },
        { role: "assistant", content: [{ type: "text", text: "hi" }], timestamp: 4 },
        { role: "user", content: "skill time", timestamp: 5 },
      ]),
    );
    for await (const _ev of wave3) {
      // Drain stream events.
    }
    await wave3.result();
    assert.equal(spawnCount, 2);
    assert.deepEqual(calls, ["dispose:1", "init:2", "resume:2:sess-1-2", "prompt:2"]);
    assert.equal(aliveClient?.isAlive, true);
    assert.deepEqual(sessionMcpCalls, [
      {
        method: "newSession",
        mcpServers: [
          {
            type: "http",
            name: "pi-warmup-test",
            url: bridge.url!,
            headers: [{ name: "x-pi-bridge-token", value: "tok-warmup" }],
            _meta: { antigravity: { forceAllToolsEager: true } },
          },
        ],
      },
      {
        method: "newSession",
        mcpServers: [
          {
            type: "http",
            name: "pi-warmup-test",
            url: bridge.url!,
            headers: [{ name: "x-pi-bridge-token", value: "tok-warmup" }],
            _meta: { antigravity: { forceAllToolsEager: true } },
          },
        ],
      },
      {
        method: "resumeSession",
        mcpServers: [
          {
            type: "http",
            name: "pi-warmup-test",
            url: bridge.url!,
            headers: [{ name: "x-pi-bridge-token", value: "tok-warmup" }],
            _meta: { antigravity: { forceAllToolsEager: true } },
          },
        ],
      },
    ]);
    await runtime.dispose();
  } finally {
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("antigravityExtension defers CLI flag reads and adheres to Pi 1.9.0 wrapper/lifecycle hooks", async () => {
  const flagValues = new Map<string, unknown>();
  const handlers = new Map<
    string,
    Array<(event: unknown, ctx: unknown) => Promise<unknown> | unknown>
  >();
  const commands = new Map<string, { handler: (args: string, ctx: unknown) => Promise<void> }>();
  let activeTools: string[] = ["read", "bash"];
  let registeredTool:
    | {
        exposure?: string;
        defaultActive?: boolean;
        execute: (
          id: string,
          params: { tool: string; kind?: string; input: Record<string, unknown> },
        ) => Promise<{ terminate?: boolean }>;
      }
    | undefined;

  let registeredProviderConfig:
    | {
        models?: Array<{
          id: string;
          thinkingLevelMap?: Record<string, string | null | undefined>;
        }>;
      }
    | undefined;

  const mockPi = {
    registerFlag() {},
    getFlag(name: string) {
      return flagValues.get(name);
    },
    getAllTools: () => [
      { name: "read", description: "Read", parameters: {} },
      { name: "bash", description: "Bash", parameters: {} },
      { name: "antigravity", description: "", parameters: {}, exposure: "model-only" },
    ],
    getActiveTools: () => [...activeTools],
    setActiveTools(next: string[]) {
      activeTools = [...next];
    },
    getCommands: () => [],
    registerProvider(_id: string, config: typeof registeredProviderConfig) {
      registeredProviderConfig = config;
    },
    registerTool(def: typeof registeredTool) {
      registeredTool = def;
    },
    registerEntryRenderer() {},
    registerCommand(name: string, def: { handler: (args: string, ctx: unknown) => Promise<void> }) {
      commands.set(name, def);
    },
    on(event: string, handler: (event: unknown, ctx: unknown) => Promise<unknown> | unknown) {
      const list = handlers.get(event) ?? [];
      list.push(handler);
      handlers.set(event, list);
    },
    appendEntry() {},
  };

  antigravityExtension(mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

  assert.ok(registeredProviderConfig?.models);
  const regById = new Map(registeredProviderConfig.models.map((m) => [m.id, m]));
  assert.equal(regById.get("gemini-4-neon")?.thinkingLevelMap?.xhigh, "xhigh");
  assert.equal(regById.get("gemini-4-hydrogen")?.thinkingLevelMap?.xhigh, "xhigh");
  assert.equal(regById.get("gemini-4-carbon")?.thinkingLevelMap?.xhigh, undefined);

  assert.ok(registeredTool);
  assert.equal(registeredTool.exposure, "model-only");
  assert.equal(registeredTool.defaultActive, false);
  assert.ok((handlers.get("agent_settled")?.length ?? 0) >= 1);
  const missingToolRes = await registeredTool.execute("missing-id", { tool: "Read a", input: {} });
  assert.equal(missingToolRes.terminate, undefined);

  // Pi populates CLI flag values after extension factory execution.
  flagValues.set("agy-tools", "agy");
  flagValues.set("agy-plan", true);

  const statuses: Array<string | undefined> = [];
  const notifications: string[] = [];
  const mockCtx = {
    hasUI: true,
    cwd: "/work",
    model: { provider: "antigravity", id: "gemini-4-hydrogen" },
    sessionManager: {
      getSessionId: () => "pi-flag-test",
      getBranch: () => [],
      getEntries: () => [],
    },
    ui: {
      theme: { fg: (_level: string, text: string) => text },
      setStatus: (_id: string, text: string | undefined) => statuses.push(text),
      notify: (msg: string) => notifications.push(msg),
    },
  };

  try {
    for (const handler of handlers.get("session_start") ?? []) {
      await handler({}, { ...mockCtx, hasUI: false, model: { provider: "other", id: "m" } });
    }
    assert.equal(activeTools.includes("antigravity"), false);

    await commands.get("agy-doctor")?.handler("", mockCtx);
    const doctorReport = notifications[0] ?? "";
    assert.match(doctorReport, /- Tool mode: native/);
    assert.match(doctorReport, /- Execution mode: plan/);

    const statusHandler = commands.get("agy-tools")?.handler;
    notifications.length = 0;
    await statusHandler?.("", mockCtx);
    assert.match(notifications[0] ?? "", /acp:agy/);

    // session_tree re-syncs antigravity wrapper tool after Pi restores transcript tools.
    activeTools = ["read", "bash"];
    for (const handler of handlers.get("session_tree") ?? []) {
      await handler({}, mockCtx);
    }
    assert.equal(activeTools.includes("antigravity"), true);

    // before_agent_start with a non-Antigravity model (e.g. virtual router) does not throw or strip active wrapper.
    for (const handler of handlers.get("before_agent_start") ?? []) {
      await handler(
        { systemPromptOptions: { skills: [] } },
        { ...mockCtx, model: { provider: "virtual-router", id: "auto" } },
      );
    }

    // Non-antigravity status update is cleared; antigravity renders acp:agy plan.
    for (const handler of handlers.get("model_select") ?? []) {
      await handler({}, { ...mockCtx, model: { provider: "other", id: "m" } });
    }
    assert.equal(statuses.at(-1), undefined);
    assert.equal(activeTools.includes("antigravity"), false);
  } finally {
    for (const handler of handlers.get("session_shutdown") ?? []) {
      await handler({}, mockCtx);
    }
  }
});

test("setup stall and abort during resumeSession dispose client without wiping stored conversationId", async () => {
  let disposeCount = 0;
  let newSessionCalls = 0;
  const resumedIds: string[] = [];
  let mode: "hang_init" | "hang_resume" | "ok" = "hang_init";

  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    firstResponseTimeoutMs: 40,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => {
      let alive = true;
      return {
        get isAlive() {
          return alive;
        },
        async initialize(opts) {
          if (mode === "hang_init") {
            return new Promise((_, reject) => {
              const t = setTimeout(
                () => reject(new AcpRequestStallError("initialize", opts?.timeoutMs ?? 40)),
                opts?.timeoutMs ?? 40,
              );
              t.unref?.();
            });
          }
          return { protocolVersion: 1 };
        },
        async newSession() {
          newSessionCalls += 1;
          return { sessionId: "fresh-should-not-happen" };
        },
        async resumeSession(opts) {
          resumedIds.push(opts.sessionId);
          if (mode === "hang_resume") {
            return new Promise((_resolve, reject) => {
              opts.signal?.addEventListener(
                "abort",
                () => {
                  const err = new Error("aborted");
                  err.name = "AbortError";
                  reject(err);
                },
                { once: true },
              );
            });
          }
          return { sessionId: opts.sessionId };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "resumed-ok" },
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

  // 1. Stall during initialize surfaces non-retryable AgyFirstResponseTimeoutError and disposes client.
  const branchEntries = [
    {
      type: "custom",
      customType: AGY_STATE_ENTRY_TYPE,
      data: {
        version: 1,
        kind: "conversation",
        sessionId: "pi-setup-1",
        conversationId: "stored-conv-1",
        cwd: "/work",
        turns: 2,
      },
    },
  ];
  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-setup-1",
    getBranchEntries: () => branchEntries,
    replayStore: new AgyReplayStore(),
  });

  const stalledMsg = await streamSimple(
    testModel(),
    makeTranscript([{ role: "user", content: "hi", timestamp: 0 }]),
  ).result();
  assert.equal(stalledMsg.stopReason, "error");
  assert.match(stalledMsg.errorMessage ?? "", /within .*s — cancelled stalled turn/);
  assert.equal(isRetryableAssistantError(stalledMsg), false);
  assert.equal(disposeCount, 1);

  // 2. Abort during resumeSession disposes client without wiping stored conversationId or calling newSession.
  mode = "hang_resume";

  const abort = new AbortController();
  setTimeout(() => abort.abort(), 20);
  const abortedMsg = await streamSimple(
    testModel(),
    makeTranscript([{ role: "user", content: "hi", timestamp: 1 }]),
    { signal: abort.signal },
  ).result();
  assert.equal(abortedMsg.stopReason, "aborted");
  assert.equal(newSessionCalls, 0);
  assert.equal(disposeCount, 2);
  assert.deepEqual(resumedIds, ["stored-conv-1"]);

  // Subsequent turn still resumes the same stored-conv-1 cleanly.
  mode = "ok";
  const okMsg = await streamSimple(
    testModel(),
    makeTranscript([{ role: "user", content: "hi again", timestamp: 2 }]),
  ).result();
  assert.equal(okMsg.stopReason, "stop");
  assert.equal(newSessionCalls, 0);
  assert.deepEqual(resumedIds, ["stored-conv-1", "stored-conv-1"]);
  await runtime.dispose();
});

test("stopReason max_turn_requests and refusal fail fast without retries while max_tokens maps to length", async () => {
  const stopReasons = ["max_turn_requests", "refusal", "max_tokens"] as const;
  let index = 0;

  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "stop-reason-sess" };
      },
      async resumeSession() {
        return { sessionId: "stop-reason-sess" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {},
      async prompt(_sid, _blocks, opts) {
        const stopReason = stopReasons[index++] ?? "end_turn";
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: `partial:${stopReason}` },
        });
        return { stopReason };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-stop-reasons",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    const msg1 = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "1", timestamp: 1 }]),
    ).result();
    assert.equal(msg1.stopReason, "error");
    assert.match(msg1.errorMessage ?? "", /max_turn_requests/);
    assert.equal(isRetryableAssistantError(msg1), false);
    assert.deepEqual(msg1.content, [{ type: "text", text: "partial:max_turn_requests" }]);

    const msg2 = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "2", timestamp: 2 }]),
    ).result();
    assert.equal(msg2.stopReason, "error");
    assert.match(msg2.errorMessage ?? "", /refusal/);
    assert.equal(isRetryableAssistantError(msg2), false);
    assert.deepEqual(msg2.content, [{ type: "text", text: "partial:refusal" }]);

    const msg3 = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "3", timestamp: 3 }]),
    ).result();
    assert.equal(msg3.stopReason, "length");
    assert.deepEqual(msg3.content, [{ type: "text", text: "partial:max_tokens" }]);
  } finally {
    await runtime.dispose();
  }
});

test("host Hindsight detection injects HINDSIGHT_DISABLE_HOOKS=1 into warmed and active agy acp env", async () => {
  assert.equal(hasHostHindsightTools([{ name: "read" }, { name: "bash" }]), false);
  assert.equal(hasHostHindsightTools([{ name: "read" }, { name: "hindsight_search_pages" }]), true);

  assert.equal(resolveAgyChildEnv({ hostHindsightActive: false }), undefined);
  assert.deepEqual(resolveAgyChildEnv({ hostHindsightActive: false, env: { CUSTOM: "1" } }), {
    CUSTOM: "1",
  });
  assert.deepEqual(resolveAgyChildEnv({ hostHindsightActive: true, ambientEnv: {} }), {
    [HINDSIGHT_DISABLE_HOOKS_ENV]: "1",
  });
  assert.deepEqual(
    resolveAgyChildEnv({
      hostHindsightActive: true,
      env: { [HINDSIGHT_DISABLE_HOOKS_ENV]: "" },
      ambientEnv: {},
    }),
    { [HINDSIGHT_DISABLE_HOOKS_ENV]: "" },
  );
  assert.deepEqual(
    resolveAgyChildEnv({
      hostHindsightActive: true,
      env: { CUSTOM: "1" },
      ambientEnv: { [HINDSIGHT_DISABLE_HOOKS_ENV]: "0" },
    }),
    { CUSTOM: "1" },
  );

  let spawnCount = 0;
  const seenEnvs: Array<NodeJS.ProcessEnv | undefined> = [];
  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    isHostHindsightActive: () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: (opts) => {
      spawnCount += 1;
      seenEnvs.push(opts.env);
      return {
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: "hindsight-dedupe-sess" };
        },
        async resumeSession() {
          return { sessionId: "hindsight-dedupe-sess" };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "ok" },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      };
    },
  });

  try {
    await runtime.warmupClient();
    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-hs-1",
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });
    const msg = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "hello", timestamp: 1 }]),
    ).result();
    assert.equal(msg.stopReason, "stop");
    assert.equal(spawnCount, 1);
    assert.deepEqual(seenEnvs, [{ [HINDSIGHT_DISABLE_HOOKS_ENV]: "1" }]);
  } finally {
    await runtime.dispose();
  }
});

test("mid-turn steering in acp:pi flushes executed tool results, cancels superseded prompt, and sends steered prompt", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-steer-pi-"));
  const bridge = new AgyPiBridge("pi-steer-test");
  bridge.setToolSource(() => [
    { name: "bash", description: "run bash", parameters: {} },
    { name: "edit", description: "edit file", parameters: {} },
  ]);
  bridge.refreshTools();
  await bridge.start();

  const events: string[] = [];
  const seenPrompts: Array<{ sessionId: string; text: string }> = [];
  let activePromptCalls = 0;
  let maxConcurrentPrompts = 0;
  let bashResult: { isError?: boolean; text?: string } | undefined;
  let editResult: { isError?: boolean; text?: string } | undefined;
  let cancelResolve: (() => void) | undefined;

  const persistedStates: AgyConversationState[] = [];
  const trackedRuntime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-steer",
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    onPersistedState: (s) => persistedStates.push(s),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "steer-sess-1" };
      },
      async resumeSession() {
        return { sessionId: "steer-sess-1" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {
        events.push("cancelSession");
        cancelResolve?.();
      },
      async prompt(sid, blocks, opts) {
        activePromptCalls += 1;
        maxConcurrentPrompts = Math.max(maxConcurrentPrompts, activePromptCalls);
        const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
        seenPrompts.push({ sessionId: sid, text });
        const callNumber = seenPrompts.length;

        try {
          if (callNumber === 1) {
            opts?.signal?.addEventListener(
              "abort",
              () => {
                events.push("cancelSession");
                cancelResolve?.();
              },
              { once: true },
            );
            opts?.onUpdate?.({
              sessionUpdate: "tool_call",
              toolCallId: "tc-bash-1",
              name: "pi__bash",
              title: "pi__bash",
              status: "in_progress",
            });
            const bashPromise = fetch(bridge.url!, {
              method: "POST",
              headers: {
                "content-type": "application/json",
                "x-pi-bridge-token": "tok-steer",
              },
              body: JSON.stringify({
                jsonrpc: "2.0",
                id: 1,
                method: "tools/call",
                params: { name: "pi__bash", arguments: { command: "echo ok" } },
              }),
            }).then(async (res) => {
              const json = (await res.json()) as {
                result: { isError?: boolean; content: Array<{ text?: string }> };
              };
              bashResult = {
                isError: json.result.isError,
                text: json.result.content[0]?.text,
              };
              events.push("bash_http_resolved");
              opts?.onUpdate?.({
                sessionUpdate: "tool_call_update",
                toolCallId: "tc-bash-1",
                status: "completed",
              });
              events.push("bash_acp_ack");
            });

            const editPromise = fetch(bridge.url!, {
              method: "POST",
              headers: {
                "content-type": "application/json",
                "x-pi-bridge-token": "tok-steer",
              },
              body: JSON.stringify({
                jsonrpc: "2.0",
                id: 2,
                method: "tools/call",
                params: { name: "pi__edit", arguments: { path: "a.txt" } },
              }),
            }).then(async (res) => {
              const json = (await res.json()) as {
                result: { isError?: boolean; content: Array<{ text?: string }> };
              };
              editResult = {
                isError: json.result.isError,
                text: json.result.content[0]?.text,
              };
              events.push("edit_http_resolved");
            });

            await Promise.all([
              bashPromise,
              editPromise,
              new Promise<void>((resolve) => {
                cancelResolve = resolve;
              }),
            ]);
            events.push("prompt1_settled");
            return { stopReason: "cancelled" };
          }

          events.push("prompt2_started");
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "参数优化建议如下" },
          });
          return {
            stopReason: "end_turn",
            usage: { inputTokens: 50, outputTokens: 20, totalTokens: 70 },
          };
        } finally {
          activePromptCalls -= 1;
        }
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => trackedRuntime,
    getSessionId: () => "01a2019e-22eb-778f-8fc3-8c477c907c01",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    const turn1Messages: unknown[] = [
      {
        role: "system",
        content: "",
        sections: { customNote: "CUSTOM_SYS_NOTE" },
        timestamp: 0,
      },
      { role: "user", content: "取消硬限，改用权重隔离", timestamp: 1 },
    ];
    const wave1 = streamSimple(testModel(), makeTranscript(turn1Messages));
    const msg1 = await wave1.result();
    assert.equal(msg1.stopReason, "toolUse");
    const toolCalls = msg1.content.filter((b) => b.type === "toolCall");
    const bashCall = toolCalls.find((c) => c.name === "bash");
    assert.ok(bashCall);
    while (bridge.pendingCount < 2) {
      await new Promise((r) => setTimeout(r, 5));
    }

    // Only bash was executed before user steered with a new message.
    const steeredMessages: unknown[] = [
      ...turn1Messages,
      msg1,
      {
        role: "toolResult",
        toolCallId: bashCall.id,
        toolName: "bash",
        content: [{ type: "text", text: "检查通过" }],
        isError: false,
        timestamp: 2,
      },
      { role: "user", content: "参数上还有什么值得优化的吗？", timestamp: 3 },
    ];

    const turn2 = streamSimple(testModel(), makeTranscript(steeredMessages));
    const msg2 = await turn2.result();
    assert.equal(msg2.stopReason, "stop");
    assert.deepEqual(msg2.content, [{ type: "text", text: "参数优化建议如下" }]);

    assert.equal(maxConcurrentPrompts, 1);
    assert.deepEqual(bashResult, { isError: false, text: "检查通过" });
    assert.equal(editResult?.isError, true);

    assert.ok(events.indexOf("bash_acp_ack") >= 0);
    assert.ok(events.indexOf("bash_acp_ack") < events.indexOf("cancelSession"));
    assert.ok(events.indexOf("prompt1_settled") < events.indexOf("prompt2_started"));

    assert.equal(seenPrompts.length, 2);
    assert.equal(seenPrompts[0]?.sessionId, "steer-sess-1");
    assert.match(seenPrompts[0]?.text ?? "", /CUSTOM_SYS_NOTE/);
    assert.match(seenPrompts[0]?.text ?? "", /取消硬限，改用权重隔离/);
    assert.equal(seenPrompts[1]?.sessionId, "steer-sess-1");
    assert.equal(seenPrompts[1]?.text, "参数上还有什么值得优化的吗？");
    assert.equal(seenPrompts[1]?.text.includes("CUSTOM_SYS_NOTE"), false);
    assert.equal(persistedStates.length, 2);
    assert.equal(persistedStates[0]?.turns, 1);
    assert.equal(persistedStates[1]?.turns, 2);
  } finally {
    await trackedRuntime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("mid-turn steering in acp:agy (native) interrupts in-flight and settled waves and sends steered prompt", async () => {
  for (const mode of ["inflight", "settled"] as const) {
    let promptCount = 0;
    let cancelCount = 0;
    let releasePrompt1: (() => void) | undefined;
    const seenTexts: string[] = [];

    const runtime = new AgyRuntime({
      cwd: "/work",
      getToolMode: () => "native",
      cancelGraceMs: 100,
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: `native-steer-${mode}` };
        },
        async resumeSession() {
          return { sessionId: `native-steer-${mode}` };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {
          cancelCount += 1;
          releasePrompt1?.();
        },
        async prompt(_sid, blocks, opts) {
          promptCount += 1;
          const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
          seenTexts.push(text);
          if (promptCount === 1) {
            opts?.onUpdate?.({
              sessionUpdate: "tool_call",
              toolCallId: "n1",
              title: "Run check",
              kind: "execute",
              status: "in_progress",
            });
            opts?.onUpdate?.({
              sessionUpdate: "tool_call_update",
              toolCallId: "n1",
              status: "completed",
              content: [{ type: "content", content: { type: "text", text: "done" } }],
            });
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "stale-turn-1-reply" },
            });
            if (mode === "inflight") {
              await new Promise<void>((resolve) => {
                releasePrompt1 = resolve;
                opts?.signal?.addEventListener(
                  "abort",
                  () => {
                    cancelCount += 1;
                    resolve();
                  },
                  { once: true },
                );
              });
              return { stopReason: "cancelled" };
            }
            return { stopReason: "end_turn" };
          }

          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "fresh-steered-reply" },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => `pi-native-steer-${mode}`,
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });

    try {
      const m0: unknown[] = [{ role: "user", content: "first", timestamp: 1 }];
      const wave1 = streamSimple(testModel(), makeTranscript(m0));
      const msg1 = await wave1.result();
      assert.equal(msg1.stopReason, "toolUse");
      const wrapperCall = msg1.content.find((b) => b.type === "toolCall");
      assert.ok(wrapperCall);

      if (mode === "settled") {
        // Give prompt #1 a microtask to settle before Wave 2 arrives with a steered user message.
        await new Promise((r) => setTimeout(r, 10));
      }

      const steered = [
        ...m0,
        msg1,
        {
          role: "toolResult",
          toolCallId: wrapperCall.id,
          toolName: "antigravity",
          content: [{ type: "text", text: "done" }],
          isError: false,
          timestamp: 2,
        },
        { role: "user", content: "参数上还有什么值得优化的吗？", timestamp: 3 },
      ];
      const wave2 = streamSimple(testModel(), makeTranscript(steered));
      const msg2 = await wave2.result();
      assert.equal(msg2.stopReason, "stop");
      assert.deepEqual(msg2.content, [{ type: "text", text: "fresh-steered-reply" }]);
      assert.equal(promptCount, 2);
      assert.deepEqual(seenTexts, ["first", "参数上还有什么值得优化的吗？"]);
      assert.equal(cancelCount, mode === "inflight" ? 1 : 0);
    } finally {
      await runtime.dispose();
    }
  }
});

test("settleAfterAgentEnd cancels unsettled turn and pending bridge calls, persists state, and unblocks next turn", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-agent-end-"));
  const bridge = new AgyPiBridge("pi-agent-end-test");
  bridge.setToolSource(() => [{ name: "bash", description: "run bash", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  let promptCount = 0;
  let cancelCount = 0;
  let releasePrompt1: (() => void) | undefined;
  let pendingCallResult: { isError?: boolean } | undefined;
  const persisted: AgyConversationState[] = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-end",
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    onPersistedState: (s) => persisted.push(s),
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "agent-end-sess" };
      },
      async resumeSession() {
        return { sessionId: "agent-end-sess" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {
        cancelCount += 1;
        releasePrompt1?.();
      },
      async prompt(_sid, blocks, opts) {
        promptCount += 1;
        if (promptCount === 1) {
          let aborted = false;
          opts?.signal?.addEventListener(
            "abort",
            () => {
              aborted = true;
              cancelCount += 1;
              releasePrompt1?.();
            },
            { once: true },
          );
          opts?.onUpdate?.({
            sessionUpdate: "agent_thought_chunk",
            content: { type: "text", text: "thinking" },
          });
          const callRes = await fetch(bridge.url!, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              "x-pi-bridge-token": "tok-end",
            },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 1,
              method: "tools/call",
              params: { name: "pi__bash", arguments: { command: "echo blocked" } },
            }),
          });
          const json = (await callRes.json()) as { result: { isError?: boolean } };
          pendingCallResult = json.result;
          if (!aborted) {
            await new Promise<void>((resolve) => {
              releasePrompt1 = resolve;
            });
          }
          return { stopReason: "cancelled" };
        }
        const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("");
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: `reply:${text}` },
        });
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-agent-end",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    const wave1 = streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "run blocked", timestamp: 1 }]),
    );
    const msg1 = await wave1.result();
    assert.equal(msg1.stopReason, "toolUse");
    assert.equal(bridge.pendingCount, 1);

    // Simulate Pi terminating the agent run early (e.g. beforeToolCall terminate: true) -> agent_end fires.
    await runtime.settleAfterAgentEnd();
    assert.equal(bridge.pendingCount, 0);
    assert.equal(pendingCallResult?.isError, true);
    assert.equal(cancelCount, 1);
    assert.equal(persisted.length, 1);
    assert.equal(persisted[0]?.turns, 1);

    const wave2 = streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "next turn", timestamp: 2 }]),
    );
    const msg2 = await wave2.result();
    assert.equal(msg2.stopReason, "stop");
    assert.deepEqual(msg2.content, [{ type: "text", text: "reply:next turn" }]);
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("bridged pi__read image result strips MCP image payload and continues same ACP session with inline image blocks", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-img-single-"));
  const bridge = new AgyPiBridge("pi-img-single");
  bridge.setToolSource(() => [{ name: "read", description: "read file", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  const events: string[] = [];
  const seenPrompts: Array<{
    sessionId: string;
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  let mcpToolContent: Array<{ type: string; text?: string }> | undefined;
  let releasePrompt1: (() => void) | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-img",
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "img-sess-1" };
      },
      async resumeSession() {
        return { sessionId: "img-sess-1" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {
        events.push("cancelSession");
        releasePrompt1?.();
      },
      async prompt(sid, blocks, opts) {
        seenPrompts.push({ sessionId: sid, blocks });
        if (seenPrompts.length === 1) {
          opts?.signal?.addEventListener(
            "abort",
            () => {
              events.push("cancelSession");
              releasePrompt1?.();
            },
            { once: true },
          );
          opts?.onUpdate?.({
            sessionUpdate: "tool_call",
            toolCallId: "tc-read-1",
            name: "pi__read",
            title: "pi__read",
            status: "in_progress",
          });
          const res = await fetch(bridge.url!, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              "x-pi-bridge-token": "tok-img",
            },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 1,
              method: "tools/call",
              params: { name: "pi__read", arguments: { path: "refs/face.jpg" } },
            }),
          });
          const json = (await res.json()) as {
            result: { content: Array<{ type: string; text?: string }> };
          };
          mcpToolContent = json.result.content;
          events.push("mcp_http_resolved");
          opts?.onUpdate?.({
            sessionUpdate: "tool_call_update",
            toolCallId: "tc-read-1",
            status: "completed",
          });
          events.push("acp_tool_ack");
          await new Promise<void>((resolve) => {
            releasePrompt1 = resolve;
          });
          events.push("prompt1_settled");
          return { stopReason: "cancelled" };
        }

        events.push("prompt2_started");
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "saw-image-ok" },
        });
        return {
          stopReason: "end_turn",
          usage: { inputTokens: 100, outputTokens: 10, totalTokens: 110 },
        };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-img-1",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    let messages: unknown[] = [
      {
        role: "system",
        content: "",
        sections: { customNote: "CUSTOM_SYS_ONCE" },
        timestamp: 0,
      },
      { role: "user", content: "inspect refs/face.jpg", timestamp: 1 },
    ];
    const wave1 = streamSimple(testModel(), makeTranscript(messages));
    const events1 = [];
    for await (const ev of wave1) events1.push(ev);
    assertDeltasMatchPartial(events1);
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
        content: [
          { type: "text", text: "Read image file [image/jpeg]" },
          { type: "image", data: "aW1nMQ==", mimeType: "image/jpeg" },
        ],
        isError: false,
        timestamp: 2,
      },
    ];

    const wave2 = streamSimple(testModel(), makeTranscript(messages));
    const events2 = [];
    for await (const ev of wave2) events2.push(ev);
    assertDeltasMatchPartial(events2);
    const msg2 = await wave2.result();
    assert.equal(msg2.stopReason, "stop");
    assert.deepEqual(msg2.content, [{ type: "text", text: "saw-image-ok" }]);

    assert.ok(mcpToolContent);
    assert.equal(
      mcpToolContent.some((b) => b.type === "image"),
      false,
    );
    assert.match(
      mcpToolContent[1]?.text ?? "",
      /delivered inline in the immediate continuation message/,
    );

    assert.ok(events.indexOf("acp_tool_ack") >= 0);
    assert.ok(events.indexOf("acp_tool_ack") < events.indexOf("cancelSession"));
    assert.ok(events.indexOf("prompt1_settled") < events.indexOf("prompt2_started"));

    assert.equal(seenPrompts.length, 2);
    assert.equal(seenPrompts[0]?.sessionId, "img-sess-1");
    assert.equal(seenPrompts[1]?.sessionId, "img-sess-1");
    assert.match(seenPrompts[0]?.blocks[0]?.text ?? "", /CUSTOM_SYS_ONCE/);
    assert.equal((seenPrompts[1]?.blocks[0]?.text ?? "").includes("CUSTOM_SYS_ONCE"), false);
    assert.match(
      seenPrompts[1]?.blocks[0]?.text ?? "",
      /1\. read \("refs\/face\.jpg"\) — image\/jpeg/,
    );
    assert.deepEqual(seenPrompts[1]?.blocks[1], {
      type: "image",
      data: "aW1nMQ==",
      mimeType: "image/jpeg",
    });
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("parallel bridged calls (pi__read image + pi__bash text) wait for sibling completion before image handoff", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-img-parallel-"));
  const bridge = new AgyPiBridge("pi-img-parallel");
  bridge.setToolSource(() => [
    { name: "read", description: "read file", parameters: {} },
    { name: "bash", description: "run bash", parameters: {} },
  ]);
  bridge.refreshTools();
  await bridge.start();

  const events: string[] = [];
  const seenPrompts: Array<{
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  let releasePrompt1: (() => void) | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-par",
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "par-sess-1" };
      },
      async resumeSession() {
        return { sessionId: "par-sess-1" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {
        events.push("cancelSession");
        releasePrompt1?.();
      },
      async prompt(_sid, blocks, opts) {
        seenPrompts.push({ blocks });
        if (seenPrompts.length === 1) {
          opts?.signal?.addEventListener(
            "abort",
            () => {
              events.push("cancelSession");
              releasePrompt1?.();
            },
            { once: true },
          );
          opts?.onUpdate?.({
            sessionUpdate: "tool_call",
            toolCallId: "tc-read-par",
            name: "pi__read",
            title: "pi__read",
            status: "in_progress",
          });
          const readReq = fetch(bridge.url!, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              "x-pi-bridge-token": "tok-par",
            },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 1,
              method: "tools/call",
              params: { name: "pi__read", arguments: { path: "grid.png" } },
            }),
          }).then(async (res) => {
            await res.json();
            events.push("read_http_resolved");
            opts?.onUpdate?.({
              sessionUpdate: "tool_call_update",
              toolCallId: "tc-read-par",
              status: "completed",
            });
          });

          // Simulate sibling tool call arriving slightly after wave 1 starts.
          const bashReq = (async () => {
            await new Promise((r) => setTimeout(r, 15));
            opts?.onUpdate?.({
              sessionUpdate: "tool_call",
              toolCallId: "tc-bash-par",
              name: "pi__bash",
              title: "pi__bash",
              status: "in_progress",
            });
            const res = await fetch(bridge.url!, {
              method: "POST",
              headers: {
                "content-type": "application/json",
                "x-pi-bridge-token": "tok-par",
              },
              body: JSON.stringify({
                jsonrpc: "2.0",
                id: 2,
                method: "tools/call",
                params: { name: "pi__bash", arguments: { command: "ls" } },
              }),
            });
            await res.json();
            events.push("bash_http_resolved");
            opts?.onUpdate?.({
              sessionUpdate: "tool_call_update",
              toolCallId: "tc-bash-par",
              status: "completed",
            });
            events.push("bash_acp_ack");
          })();

          await Promise.all([
            readReq,
            bashReq,
            new Promise<void>((resolve) => {
              releasePrompt1 = resolve;
            }),
          ]);
          return { stopReason: "cancelled" };
        }

        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "parallel-done" },
        });
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-par-1",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    let messages: unknown[] = [{ role: "user", content: "check grid and ls", timestamp: 1 }];
    const wave1 = streamSimple(testModel(), makeTranscript(messages));
    const msg1 = await wave1.result();
    assert.equal(msg1.stopReason, "toolUse");
    const readCall = msg1.content.find((b) => b.type === "toolCall" && b.name === "read");
    assert.ok(readCall && readCall.type === "toolCall");

    // Wait until the sibling parallel `pi__bash` call has also arrived at the bridge.
    while (bridge.pendingCount < 2) {
      await new Promise((r) => setTimeout(r, 5));
    }

    // Wave 2 resolves only `read` (image) while `bash` is still pending on the bridge.
    messages = [
      ...messages,
      msg1,
      {
        role: "toolResult",
        toolCallId: readCall.id,
        toolName: "read",
        content: [
          { type: "text", text: "Read image file [image/png]" },
          { type: "image", data: "Z3JpZA==", mimeType: "image/png" },
        ],
        isError: false,
        timestamp: 2,
      },
    ];

    const wave2 = streamSimple(testModel(), makeTranscript(messages));
    const msg2 = await wave2.result();
    assert.equal(msg2.stopReason, "toolUse");
    const bashCall = msg2.content.find((b) => b.type === "toolCall" && b.name === "bash");
    assert.ok(bashCall && bashCall.type === "toolCall");
    assert.equal(seenPrompts.length, 1);

    // Wave 3 resolves `bash` -> now all pending bridge calls are done, triggering image handoff.
    messages = [
      ...messages,
      msg2,
      {
        role: "toolResult",
        toolCallId: bashCall.id,
        toolName: "bash",
        content: [{ type: "text", text: "file1.txt" }],
        isError: false,
        timestamp: 3,
      },
    ];

    const wave3 = streamSimple(testModel(), makeTranscript(messages));
    const msg3 = await wave3.result();
    assert.equal(msg3.stopReason, "stop");
    assert.deepEqual(msg3.content, [{ type: "text", text: "parallel-done" }]);
    assert.equal(seenPrompts.length, 2);
    assert.ok(events.indexOf("bash_acp_ack") >= 0);
    assert.ok(events.indexOf("bash_acp_ack") < events.indexOf("cancelSession"));
    assert.deepEqual(seenPrompts[1]?.blocks[1], {
      type: "image",
      data: "Z3JpZA==",
      mimeType: "image/png",
    });
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("serial parallel bridged pi__read image calls preserve strict image order in single continuation prompt", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-img-serial-"));
  const bridge = new AgyPiBridge("pi-img-serial");
  bridge.setToolSource(() => [{ name: "read", description: "read file", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  const seenPrompts: Array<{
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  const mcpResponses: Array<Array<{ type: string; text?: string }>> = [];
  let prompt1Aborts = 0;
  let releasePrompt1: (() => void) | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-ser",
    bridgedToolAckTimeoutMs: 500,
    siblingToolSettleMs: 50,
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "ser-sess-1" };
      },
      async resumeSession() {
        return { sessionId: "ser-sess-1" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {},
      async prompt(_sid, blocks, opts) {
        seenPrompts.push({ blocks });
        if (seenPrompts.length === 1) {
          let aborted = false;
          opts?.signal?.addEventListener(
            "abort",
            () => {
              aborted = true;
              prompt1Aborts += 1;
              releasePrompt1?.();
            },
            { once: true },
          );

          const slots = ["slot_1.png", "slot_2.png", "slot_3.png"];
          for (let i = 0; i < slots.length; i += 1) {
            if (aborted) break;
            const tcId = `tc-ser-${i + 1}`;
            opts?.onUpdate?.({
              sessionUpdate: "tool_call",
              toolCallId: tcId,
              name: "pi__read",
              title: "pi__read",
              status: "in_progress",
            });
            if (i > 0) {
              // Real agy spends ~1s preparing between in_progress and HTTP POST.
              await new Promise((r) => setTimeout(r, 40));
              if (aborted) break;
            }
            const res = await fetch(bridge.url!, {
              method: "POST",
              headers: {
                "content-type": "application/json",
                "x-pi-bridge-token": "tok-ser",
              },
              body: JSON.stringify({
                jsonrpc: "2.0",
                id: i + 1,
                method: "tools/call",
                params: { name: "pi__read", arguments: { path: slots[i] } },
              }),
            });
            const json = (await res.json()) as {
              result: { content: Array<{ type: string; text?: string }> };
            };
            mcpResponses.push(json.result.content);
            opts?.onUpdate?.({
              sessionUpdate: "tool_call_update",
              toolCallId: tcId,
              status: "completed",
            });
            if (i + 1 < slots.length) {
              // Real agy emits the next tool_call ~0.8ms after previous completed.
              await new Promise((r) => setTimeout(r, 5));
            }
          }

          if (!aborted) {
            await new Promise<void>((resolve) => {
              releasePrompt1 = resolve;
            });
          }
          return { stopReason: "cancelled" };
        }

        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "serial-3-images-done" },
        });
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-ser-1",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  const payloads = ["aW1nMQ==", "aW1nMg==", "aW1nMw=="];
  try {
    let messages: unknown[] = [
      { role: "user", content: "read 3 images in parallel", timestamp: 1 },
    ];
    for (let i = 0; i < payloads.length; i += 1) {
      const wave = streamSimple(testModel(), makeTranscript(messages));
      const msg = await wave.result();
      assert.equal(msg.stopReason, "toolUse");
      const call = msg.content.find((b) => b.type === "toolCall" && b.name === "read");
      assert.ok(call && call.type === "toolCall");
      messages = [
        ...messages,
        msg,
        {
          role: "toolResult",
          toolCallId: call.id,
          toolName: "read",
          content: [
            { type: "text", text: "Read image file [image/png]" },
            { type: "image", data: payloads[i], mimeType: "image/png" },
          ],
          isError: false,
          timestamp: i + 2,
        },
      ];
    }

    const finalWave = streamSimple(testModel(), makeTranscript(messages));
    const finalMsg = await finalWave.result();
    assert.equal(finalMsg.stopReason, "stop");
    assert.deepEqual(finalMsg.content, [{ type: "text", text: "serial-3-images-done" }]);

    assert.equal(prompt1Aborts, 1);
    assert.equal(seenPrompts.length, 2);
    assert.equal(mcpResponses.length, 3);
    for (const content of mcpResponses) {
      assert.equal(
        content.some((b) => b.type === "image"),
        false,
      );
    }

    const manifest = seenPrompts[1]?.blocks[0]?.text ?? "";
    assert.match(
      manifest,
      /1\. read \("slot_1\.png"\) — image\/png\n2\. read \("slot_2\.png"\) — image\/png\n3\. read \("slot_3\.png"\) — image\/png/,
    );
    assert.deepEqual(seenPrompts[1]?.blocks.slice(1), [
      { type: "image", data: "aW1nMQ==", mimeType: "image/png" },
      { type: "image", data: "aW1nMg==", mimeType: "image/png" },
      { type: "image", data: "aW1nMw==", mimeType: "image/png" },
    ]);
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("mixed serial parallel bridged calls (pi__read image -> pi__bash -> pi__read image) wait without premature cancel", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-img-mixed-ser-"));
  const bridge = new AgyPiBridge("pi-img-mixed-ser");
  bridge.setToolSource(() => [
    { name: "read", description: "read file", parameters: {} },
    { name: "bash", description: "run bash", parameters: {} },
  ]);
  bridge.refreshTools();
  await bridge.start();

  const seenPrompts: Array<{
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  let prompt1Aborts = 0;
  let releasePrompt1: (() => void) | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-mix",
    bridgedToolAckTimeoutMs: 500,
    siblingToolSettleMs: 50,
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "mix-sess-1" };
      },
      async resumeSession() {
        return { sessionId: "mix-sess-1" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {},
      async prompt(_sid, blocks, opts) {
        seenPrompts.push({ blocks });
        if (seenPrompts.length === 1) {
          let aborted = false;
          opts?.signal?.addEventListener(
            "abort",
            () => {
              aborted = true;
              prompt1Aborts += 1;
              releasePrompt1?.();
            },
            { once: true },
          );

          const steps = [
            { id: "tc-mix-1", name: "pi__read", args: { path: "first.png" } },
            { id: "tc-mix-2", name: "pi__bash", args: { command: "echo hi" } },
            { id: "tc-mix-3", name: "pi__read", args: { path: "second.png" } },
          ];
          for (let i = 0; i < steps.length; i += 1) {
            if (aborted) break;
            const step = steps[i]!;
            opts?.onUpdate?.({
              sessionUpdate: "tool_call",
              toolCallId: step.id,
              name: step.name,
              title: step.name,
              status: "in_progress",
            });
            if (i > 0) {
              await new Promise((r) => setTimeout(r, 40));
              if (aborted) break;
            }
            const res = await fetch(bridge.url!, {
              method: "POST",
              headers: {
                "content-type": "application/json",
                "x-pi-bridge-token": "tok-mix",
              },
              body: JSON.stringify({
                jsonrpc: "2.0",
                id: i + 1,
                method: "tools/call",
                params: { name: step.name, arguments: step.args },
              }),
            });
            await res.json();
            opts?.onUpdate?.({
              sessionUpdate: "tool_call_update",
              toolCallId: step.id,
              status: "completed",
            });
            if (i + 1 < steps.length) {
              await new Promise((r) => setTimeout(r, 5));
            }
          }

          if (!aborted) {
            await new Promise<void>((resolve) => {
              releasePrompt1 = resolve;
            });
          }
          return { stopReason: "cancelled" };
        }

        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "mixed-serial-done" },
        });
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-mix-1",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    let messages: unknown[] = [{ role: "user", content: "read, bash, read", timestamp: 1 }];

    const msg1 = await streamSimple(testModel(), makeTranscript(messages)).result();
    const read1Call = msg1.content.find((b) => b.type === "toolCall" && b.name === "read");
    assert.ok(read1Call && read1Call.type === "toolCall");
    messages = [
      ...messages,
      msg1,
      {
        role: "toolResult",
        toolCallId: read1Call.id,
        toolName: "read",
        content: [
          { type: "text", text: "Read image file [image/png]" },
          { type: "image", data: "Zmlyc3Q=", mimeType: "image/png" },
        ],
        isError: false,
        timestamp: 2,
      },
    ];

    const msg2 = await streamSimple(testModel(), makeTranscript(messages)).result();
    const bashCall = msg2.content.find((b) => b.type === "toolCall" && b.name === "bash");
    assert.ok(bashCall && bashCall.type === "toolCall");
    messages = [
      ...messages,
      msg2,
      {
        role: "toolResult",
        toolCallId: bashCall.id,
        toolName: "bash",
        content: [{ type: "text", text: "hi" }],
        isError: false,
        timestamp: 3,
      },
    ];

    const msg3 = await streamSimple(testModel(), makeTranscript(messages)).result();
    const read2Call = msg3.content.find((b) => b.type === "toolCall" && b.name === "read");
    assert.ok(read2Call && read2Call.type === "toolCall");
    messages = [
      ...messages,
      msg3,
      {
        role: "toolResult",
        toolCallId: read2Call.id,
        toolName: "read",
        content: [
          { type: "text", text: "Read image file [image/png]" },
          { type: "image", data: "c2Vjb25k", mimeType: "image/png" },
        ],
        isError: false,
        timestamp: 4,
      },
    ];

    const msg4 = await streamSimple(testModel(), makeTranscript(messages)).result();
    assert.equal(msg4.stopReason, "stop");
    assert.deepEqual(msg4.content, [{ type: "text", text: "mixed-serial-done" }]);
    assert.equal(prompt1Aborts, 1);
    assert.equal(seenPrompts.length, 2);

    const manifest = seenPrompts[1]?.blocks[0]?.text ?? "";
    assert.match(
      manifest,
      /1\. read \("first\.png"\) — image\/png\n2\. read \("second\.png"\) — image\/png/,
    );
    assert.deepEqual(seenPrompts[1]?.blocks.slice(1), [
      { type: "image", data: "Zmlyc3Q=", mimeType: "image/png" },
      { type: "image", data: "c2Vjb25k", mimeType: "image/png" },
    ]);
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("stuck bridged tool ack timeout falls through to image continuation without looping", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-img-acktimeout-"));
  const bridge = new AgyPiBridge("pi-img-acktimeout");
  bridge.setToolSource(() => [{ name: "read", description: "read file", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  const seenPrompts: Array<{
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  let releasePrompt1: (() => void) | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-ack-timeout",
    bridgedToolAckTimeoutMs: 40,
    siblingToolSettleMs: 20,
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "ack-timeout-sess-1" };
      },
      async resumeSession() {
        return { sessionId: "ack-timeout-sess-1" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {},
      async prompt(_sid, blocks, opts) {
        seenPrompts.push({ blocks });
        if (seenPrompts.length === 1) {
          opts?.signal?.addEventListener(
            "abort",
            () => {
              releasePrompt1?.();
            },
            { once: true },
          );
          opts?.onUpdate?.({
            sessionUpdate: "tool_call",
            toolCallId: "tc-stuck-1",
            name: "pi__read",
            title: "pi__read",
            status: "in_progress",
          });
          const res = await fetch(bridge.url!, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              "x-pi-bridge-token": "tok-ack-timeout",
            },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 1,
              method: "tools/call",
              params: { name: "pi__read", arguments: { path: "stuck.png" } },
            }),
          });
          await res.json();
          // Intentionally omit `tool_call_update(status: "completed")` to simulate a stuck ack.
          await new Promise<void>((resolve) => {
            releasePrompt1 = resolve;
          });
          return { stopReason: "cancelled" };
        }

        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "ack-timeout-recovered" },
        });
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-ack-timeout-1",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    let messages: unknown[] = [{ role: "user", content: "inspect stuck.png", timestamp: 1 }];
    const msg1 = await streamSimple(testModel(), makeTranscript(messages)).result();
    const readCall = msg1.content.find((b) => b.type === "toolCall");
    assert.ok(readCall && readCall.type === "toolCall");

    messages = [
      ...messages,
      msg1,
      {
        role: "toolResult",
        toolCallId: readCall.id,
        toolName: "read",
        content: [
          { type: "text", text: "Read image file [image/png]" },
          { type: "image", data: "c3R1Y2s=", mimeType: "image/png" },
        ],
        isError: false,
        timestamp: 2,
      },
    ];

    const msg2 = await streamSimple(testModel(), makeTranscript(messages)).result();
    assert.equal(msg2.stopReason, "stop");
    assert.deepEqual(msg2.content, [{ type: "text", text: "ack-timeout-recovered" }]);
    assert.equal(seenPrompts.length, 2);
    assert.deepEqual(seenPrompts[1]?.blocks[1], {
      type: "image",
      data: "c3R1Y2s=",
      mimeType: "image/png",
    });
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("text-only model omits bridged tool images over MCP without cancelling the active ACP turn", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-img-textonly-"));
  const bridge = new AgyPiBridge("pi-img-textonly");
  bridge.setToolSource(() => [{ name: "read", description: "read file", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  let promptCalls = 0;
  let cancelCalls = 0;
  let mcpToolContent: Array<{ type: string; text?: string }> | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-txt",
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "txt-sess-1" };
      },
      async resumeSession() {
        return { sessionId: "txt-sess-1" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {
        cancelCalls += 1;
      },
      async prompt(_sid, _blocks, opts) {
        promptCalls += 1;
        const res = await fetch(bridge.url!, {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "x-pi-bridge-token": "tok-txt",
          },
          body: JSON.stringify({
            jsonrpc: "2.0",
            id: 1,
            method: "tools/call",
            params: { name: "pi__read", arguments: { path: "pic.png" } },
          }),
        });
        const json = (await res.json()) as {
          result: { content: Array<{ type: string; text?: string }> };
        };
        mcpToolContent = json.result.content;
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "text-only-ok" },
        });
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const textOnlyModel: Model<Api> = { ...testModel(), input: ["text"] };
  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-txt-1",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    let messages: unknown[] = [{ role: "user", content: "read pic.png", timestamp: 1 }];
    const wave1 = streamSimple(textOnlyModel, makeTranscript(messages));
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
        content: [
          { type: "text", text: "Read image file [image/png]" },
          { type: "image", data: "cGlj", mimeType: "image/png" },
        ],
        isError: false,
        timestamp: 2,
      },
    ];

    const wave2 = streamSimple(textOnlyModel, makeTranscript(messages));
    const msg2 = await wave2.result();
    assert.equal(msg2.stopReason, "stop");
    assert.deepEqual(msg2.content, [{ type: "text", text: "text-only-ok" }]);
    assert.equal(promptCalls, 1);
    assert.equal(cancelCalls, 0);
    assert.deepEqual(mcpToolContent, [
      { type: "text", text: "Read image file [image/png]" },
      { type: "text", text: "(1 image(s) omitted — this agy request is text-only)" },
    ]);
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("compaction isolates summarization on ephemeral clients and resets main ACP session with seeded history", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-compact-agents-"));
  const persisted: AgyConversationState[] = [];
  const mainSessionPrompts: Array<{ sessionId: string; text: string }> = [];
  const ephemeralClients: Array<{
    agentName?: string;
    mcpServersCount: number;
    closed: boolean;
    disposed: boolean;
    promptText: string;
  }> = [];
  const closedMainSessions: string[] = [];
  let mainSeq = 0;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    onPersistedState: (s) => persisted.push(s),
    createClient: (opts) => {
      const isEphemeral = (opts.agentName ?? "").startsWith("pi-ephemeral-");
      if (isEphemeral) {
        const record = {
          agentName: opts.agentName,
          mcpServersCount: -1,
          closed: false,
          disposed: false,
          promptText: "",
        };
        ephemeralClients.push(record);
        let alive = true;
        return {
          get isAlive() {
            return alive;
          },
          async initialize() {
            return { protocolVersion: 1 };
          },
          async newSession(newOpts) {
            record.mcpServersCount = newOpts.mcpServers?.length ?? 0;
            return { sessionId: `eph-${ephemeralClients.length}` };
          },
          async resumeSession() {
            throw new Error("ephemeral client must not resume");
          },
          async setConfigOption() {
            return {};
          },
          cancelSession() {},
          async closeSession() {
            record.closed = true;
          },
          async prompt(_sid, blocks, promptOpts) {
            record.promptText = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
            promptOpts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "## Goal\nCompacted summary" },
            });
            return {
              stopReason: "end_turn",
              usage: { inputTokens: 1200, outputTokens: 200, totalTokens: 1400 },
            };
          },
          async dispose() {
            alive = false;
            record.disposed = true;
          },
        };
      }

      let alive = true;
      return {
        get isAlive() {
          return alive;
        },
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          mainSeq += 1;
          return { sessionId: `acp-main-${mainSeq}` };
        },
        async resumeSession(rOpts) {
          return { sessionId: rOpts.sessionId };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async closeSession(sid) {
          closedMainSessions.push(sid);
        },
        async prompt(sid, blocks, promptOpts) {
          const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
          mainSessionPrompts.push({ sessionId: sid, text });
          const used = sid === "acp-main-1" ? 415_160 : 24_800;
          promptOpts?.onUpdate?.({
            sessionUpdate: "usage_update",
            used,
            size: 1_048_576,
          });
          promptOpts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: `reply from ${sid}` },
          });
          return {
            stopReason: "end_turn",
            usage: { inputTokens: used - 100, outputTokens: 100, totalTokens: used },
          };
        },
        async dispose() {
          alive = false;
        },
      };
    },
  });

  const branchEntries: Array<Record<string, unknown>> = [];
  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-01a2069c",
    getBranchEntries: () => branchEntries as never,
    getAllEntries: () => branchEntries as never,
    requireMatchingSessionId: () => true,
    replayStore: new AgyReplayStore(),
  });

  try {
    // Turn 1 on main session acp-main-1 -> 415_160 tokens.
    const t1 = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "initial task", timestamp: 1 }]),
      { sessionId: "pi-01a2069c" },
    ).result();
    assert.equal(t1.usage.totalTokens, 415_160);
    assert.equal(persisted.length, 1);
    assert.equal(persisted[0]?.conversationId, "acp-main-1");
    branchEntries.push({
      type: "custom",
      customType: AGY_STATE_ENTRY_TYPE,
      data: persisted[0],
    });

    // Compaction summarization calls (cacheRetention: "none", fresh sessionId) must run isolated.
    const c1 = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "summarize history", timestamp: 2 }]),
      { cacheRetention: "none", sessionId: "compact-1" },
    ).result();
    const c2 = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "summarize prefix", timestamp: 3 }]),
      { cacheRetention: "none", sessionId: "compact-2" },
    ).result();
    assert.equal(c1.stopReason, "stop");
    assert.equal(c2.stopReason, "stop");
    assert.equal(ephemeralClients.length, 2);
    assert.deepEqual(
      ephemeralClients.map((c) => ({
        mcp: c.mcpServersCount,
        closed: c.closed,
        disposed: c.disposed,
      })),
      [
        { mcp: 0, closed: true, disposed: true },
        { mcp: 0, closed: true, disposed: true },
      ],
    );
    // Main session acp-main-1 was never polluted and persisted state stayed at 1.
    assert.equal(mainSessionPrompts.length, 1);
    assert.equal(persisted.length, 1);

    // Append compaction entry (without calling session_compact hook to verify runtime branch check).
    branchEntries.push({ type: "compaction", summary: "Compacted summary" });

    // Turn 2 after compaction must close acp-main-1, open acp-main-2, seed summary+kept, and report 24_800!
    const t2 = await streamSimple(
      testModel(),
      makeTranscript([
        { role: "system", content: "base", timestamp: 0 },
        {
          role: "user",
          content:
            "The conversation history before this point was compacted into the following summary:\n\n<summary>\nGoal: fix video pipeline\n</summary>",
          timestamp: 1,
        },
        {
          role: "assistant",
          content: [{ type: "text", text: "Kept reply before compact" }],
          api: "antigravity-acp",
          provider: "antigravity",
          model: "gemini-4-hydrogen",
          usage: {} as never,
          stopReason: "stop",
          timestamp: 2,
        },
        { role: "user", content: "continue after compact", timestamp: 3 },
      ]),
      { sessionId: "pi-01a2069c" },
    ).result();
    assert.deepEqual(closedMainSessions, ["acp-main-1"]);

    assert.equal(t2.usage.totalTokens, 24_800);
    assert.equal(mainSessionPrompts.length, 2);
    assert.equal(mainSessionPrompts[1]?.sessionId, "acp-main-2");
    assert.match(mainSessionPrompts[1]?.text ?? "", /<conversation_history>/);
    assert.match(mainSessionPrompts[1]?.text ?? "", /Goal: fix video pipeline/);
    assert.match(mainSessionPrompts[1]?.text ?? "", /Kept reply before compact/);
    assert.match(mainSessionPrompts[1]?.text ?? "", /continue after compact$/);
    assert.equal(persisted[1]?.conversationId, "acp-main-2");
    assert.equal(persisted[1]?.turns, 1);
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("side-thread isolation, /agy-reset skip-seed, and /tree rewind invalidation behave cleanly", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-iso-agents-"));
  const mainPrompts: Array<{ sessionId: string; text: string }> = [];
  const ephemeralPrompts: string[] = [];
  const persisted: AgyConversationState[] = [];
  let mainSeq = 0;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    onPersistedState: (s) => persisted.push(s),
    createClient: (opts) => {
      const isEphemeral = (opts.agentName ?? "").startsWith("pi-ephemeral-");
      let alive = true;
      return {
        get isAlive() {
          return alive;
        },
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          if (isEphemeral) return { sessionId: `eph-${ephemeralPrompts.length + 1}` };
          mainSeq += 1;
          return { sessionId: `main-${mainSeq}` };
        },
        async resumeSession(rOpts) {
          return { sessionId: rOpts.sessionId };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async closeSession() {},
        async prompt(sid, blocks, promptOpts) {
          const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
          if (isEphemeral) {
            ephemeralPrompts.push(text);
          } else {
            mainPrompts.push({ sessionId: sid, text });
          }
          promptOpts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "ok" },
          });
          return { stopReason: "end_turn", usage: { totalTokens: 100 } };
        },
        async dispose() {
          alive = false;
        },
      };
    },
  });

  let branchEntries: Array<Record<string, unknown>> = [];
  let allEntries: Array<Record<string, unknown>> = [];
  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-main",
    getBranchEntries: () => branchEntries as never,
    getAllEntries: () => allEntries as never,
    requireMatchingSessionId: () => true,
    replayStore: new AgyReplayStore(),
  });

  try {
    // 1. Side threads (different sessionId, disableContinuation, or missing sessionId) route ephemerally.
    await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "btw question", timestamp: 1 }]),
      { sessionId: "pi-btw-1" },
    ).result();
    await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "cache warm", timestamp: 2 }]),
      { sessionId: "pi-main", disableContinuation: true },
    ).result();
    await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "missing sessionId", timestamp: 3 }]),
    ).result();
    assert.equal(ephemeralPrompts.length, 3);
    assert.equal(mainPrompts.length, 0);

    // 2. /agy-reset starts a fresh main session WITHOUT seeding prior history.
    branchEntries = [
      {
        type: "custom",
        customType: AGY_STATE_ENTRY_TYPE,
        data: {
          version: 1,
          kind: "reset",
          sessionId: "pi-main",
          cwd: "/work",
        },
      },
    ];
    allEntries = [...branchEntries];
    await streamSimple(
      testModel(),
      makeTranscript([
        { role: "user", content: "old turn", timestamp: 1 },
        {
          role: "assistant",
          content: [{ type: "text", text: "old reply" }],
          api: "antigravity-acp",
          provider: "antigravity",
          model: "gemini-4-hydrogen",
          usage: {} as never,
          stopReason: "stop",
          timestamp: 2,
        },
        { role: "user", content: "fresh after reset", timestamp: 3 },
      ]),
      { sessionId: "pi-main" },
    ).result();
    assert.equal(mainPrompts.length, 1);
    assert.equal(mainPrompts[0]?.text, "fresh after reset");

    // 3. /tree rewind: branch has turns=1 for main-1 while allEntries already advanced main-1 to turns=3.
    const markerT1 = {
      type: "custom",
      customType: AGY_STATE_ENTRY_TYPE,
      data: {
        version: 1,
        kind: "conversation",
        sessionId: "pi-main",
        conversationId: "main-1",
        cwd: "/work",
        turns: 1,
      },
    };
    const markerT3 = {
      type: "custom",
      customType: AGY_STATE_ENTRY_TYPE,
      data: {
        version: 1,
        kind: "conversation",
        sessionId: "pi-main",
        conversationId: "main-1",
        cwd: "/work",
        turns: 3,
      },
    };
    branchEntries = [markerT1];
    allEntries = [markerT1, markerT3];
    await streamSimple(
      testModel(),
      makeTranscript([
        { role: "user", content: "kept before rewind", timestamp: 1 },
        {
          role: "assistant",
          content: [{ type: "text", text: "reply at turn 1" }],
          api: "antigravity-acp",
          provider: "antigravity",
          model: "gemini-4-hydrogen",
          usage: {} as never,
          stopReason: "stop",
          timestamp: 2,
        },
        { role: "user", content: "new branch question", timestamp: 3 },
      ]),
      { sessionId: "pi-main" },
    ).result();
    assert.equal(mainPrompts.length, 2);
    assert.equal(mainPrompts[1]?.sessionId, "main-2");
    assert.match(mainPrompts[1]?.text ?? "", /reply at turn 1/);
    assert.match(mainPrompts[1]?.text ?? "", /new branch question$/);
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("bridged image handoff on Turn 1 preserves ACP session when branchEntries already include live assistant/toolResult", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-img-livebranch-"));
  const bridge = new AgyPiBridge("pi-img-livebranch");
  bridge.setToolSource(() => [{ name: "read", description: "read file", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  const seenPrompts: Array<{
    sessionId: string;
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  let newSessionCalls = 0;
  let closeSessionCalls = 0;
  let releasePrompt1: (() => void) | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-live-img",
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        newSessionCalls += 1;
        return { sessionId: `live-img-sess-${newSessionCalls}` };
      },
      async resumeSession() {
        throw new Error("should reuse live session without resume");
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {
        releasePrompt1?.();
      },
      async closeSession() {
        closeSessionCalls += 1;
      },
      async prompt(sid, blocks, opts) {
        seenPrompts.push({ sessionId: sid, blocks });
        if (seenPrompts.length === 1) {
          opts?.signal?.addEventListener(
            "abort",
            () => {
              releasePrompt1?.();
            },
            { once: true },
          );
          opts?.onUpdate?.({
            sessionUpdate: "tool_call",
            toolCallId: "tc-img-live",
            name: "pi__read",
            title: "pi__read",
            status: "in_progress",
          });
          const res = await fetch(bridge.url!, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              "x-pi-bridge-token": "tok-live-img",
            },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 1,
              method: "tools/call",
              params: { name: "pi__read", arguments: { path: "01-new-app-dialog.png" } },
            }),
          });
          await res.json();
          opts?.onUpdate?.({
            sessionUpdate: "tool_call_update",
            toolCallId: "tc-img-live",
            status: "completed",
          });
          await new Promise<void>((resolve) => {
            releasePrompt1 = resolve;
          });
          return { stopReason: "cancelled" };
        }
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "kept-same-session" },
        });
        return { stopReason: "end_turn", usage: { totalTokens: 200 } };
      },
      async dispose() {},
    }),
  });

  // Simulate realistic Pi SessionManager.getBranch() during Turn 1 before agent_end persists antigravity-state.
  const branchEntries: Array<Record<string, unknown>> = [
    { type: "session" },
    { type: "model_change" },
    { type: "message", message: { role: "user" } },
  ];
  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-324c5bde",
    getBranchEntries: () => branchEntries as never,
    getAllEntries: () => branchEntries as never,
    replayStore: new AgyReplayStore(),
  });

  try {
    const initialMessages: unknown[] = [
      {
        role: "system",
        content: "",
        sections: { project_context: "CUSTOM_SYS_TURN1" },
        timestamp: 0,
      },
      { role: "user", content: "Implement managed PG and verify screenshots", timestamp: 1 },
    ];
    const msg1 = await streamSimple(testModel(), makeTranscript(initialMessages)).result();
    assert.equal(msg1.stopReason, "toolUse");
    const toolCall = msg1.content.find((b) => b.type === "toolCall");
    assert.ok(toolCall && toolCall.type === "toolCall");

    const toolResultMsg = {
      role: "toolResult",
      toolCallId: toolCall.id,
      toolName: "read",
      content: [
        { type: "text", text: "Read image file [image/png]" },
        { type: "image", data: "cG5n", mimeType: "image/png" },
      ],
      isError: false,
      timestamp: 2,
    };
    branchEntries.push(
      { type: "message", message: msg1 },
      { type: "message", message: toolResultMsg },
    );

    const msg2 = await streamSimple(
      testModel(),
      makeTranscript([...initialMessages, msg1, toolResultMsg]),
    ).result();
    assert.equal(msg2.stopReason, "stop");
    assert.deepEqual(msg2.content, [{ type: "text", text: "kept-same-session" }]);
    assert.equal(newSessionCalls, 1);
    assert.equal(closeSessionCalls, 0);
    assert.equal(seenPrompts.length, 2);
    assert.equal(seenPrompts[0]?.sessionId, "live-img-sess-1");
    assert.equal(seenPrompts[1]?.sessionId, "live-img-sess-1");
    const prompt2Text = seenPrompts[1]?.blocks[0]?.text ?? "";
    assert.equal(prompt2Text.includes("CUSTOM_SYS_TURN1"), false);
    assert.equal(prompt2Text.includes("<conversation_history>"), false);
    assert.match(prompt2Text, /01-new-app-dialog\.png/);
    assert.deepEqual(seenPrompts[1]?.blocks[1], {
      type: "image",
      data: "cG5n",
      mimeType: "image/png",
    });
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("mid-turn steering after subagent-notify keeps existing Turn N ACP session intact without re-seeding", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-steer-livebranch-"));
  const bridge = new AgyPiBridge("pi-steer-livebranch");
  bridge.setToolSource(() => [{ name: "bash", description: "run bash", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  const seenPrompts: Array<{ sessionId: string; text: string }> = [];
  let newSessionCalls = 0;
  let resumeCalls = 0;
  let closeSessionCalls = 0;
  let releasePrompt1: (() => void) | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-steer-live",
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        newSessionCalls += 1;
        return { sessionId: `unexpected-new-${newSessionCalls}` };
      },
      async resumeSession(opts) {
        resumeCalls += 1;
        return { sessionId: opts.sessionId };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {
        releasePrompt1?.();
      },
      async closeSession() {
        closeSessionCalls += 1;
      },
      async prompt(sid, blocks, opts) {
        const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
        seenPrompts.push({ sessionId: sid, text });
        if (seenPrompts.length === 1) {
          opts?.signal?.addEventListener(
            "abort",
            () => {
              releasePrompt1?.();
            },
            { once: true },
          );
          opts?.onUpdate?.({
            sessionUpdate: "tool_call",
            toolCallId: "tc-bash-live",
            name: "pi__bash",
            title: "pi__bash",
            status: "in_progress",
          });
          const res = await fetch(bridge.url!, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              "x-pi-bridge-token": "tok-steer-live",
            },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 1,
              method: "tools/call",
              params: { name: "pi__bash", arguments: { command: "git status" } },
            }),
          });
          await res.json();
          opts?.onUpdate?.({
            sessionUpdate: "tool_call_update",
            toolCallId: "tc-bash-live",
            status: "completed",
          });
          await new Promise<void>((resolve) => {
            releasePrompt1 = resolve;
          });
          return { stopReason: "cancelled" };
        }
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "steered-same-session" },
        });
        return { stopReason: "end_turn", usage: { totalTokens: 300 } };
      },
      async dispose() {},
    }),
  });

  const branchEntries: Array<Record<string, unknown>> = [
    {
      type: "custom",
      customType: AGY_STATE_ENTRY_TYPE,
      data: {
        version: 1,
        kind: "conversation",
        sessionId: "pi-01a20b48",
        conversationId: "0f683650-live",
        cwd: "/work",
        turns: 4,
      },
    },
    { type: "custom_message", customType: "subagent-notify" },
  ];
  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-01a20b48",
    getBranchEntries: () => branchEntries as never,
    getAllEntries: () => branchEntries as never,
    replayStore: new AgyReplayStore(),
  });

  try {
    const turnMessages: unknown[] = [
      {
        role: "system",
        content: "",
        sections: { project_context: "CUSTOM_SYS_SHOULD_NOT_REPEAT" },
        timestamp: 0,
      },
      { role: "user", content: "Background task completed: worker 1", timestamp: 1 },
    ];
    const msg1 = await streamSimple(testModel(), makeTranscript(turnMessages)).result();
    assert.equal(msg1.stopReason, "toolUse");
    const bashCall = msg1.content.find((b) => b.type === "toolCall");
    assert.ok(bashCall && bashCall.type === "toolCall");

    const toolResultMsg = {
      role: "toolResult",
      toolCallId: bashCall.id,
      toolName: "bash",
      content: [{ type: "text", text: "clean" }],
      isError: false,
      timestamp: 2,
    };
    const worker2Notice = {
      role: "user",
      content: "Background task completed: worker 2 (324c5bde)",
      timestamp: 3,
    };
    branchEntries.push(
      { type: "message", message: msg1 },
      { type: "message", message: toolResultMsg },
      { type: "custom_message", customType: "subagent-notify" },
    );

    const msg2 = await streamSimple(
      testModel(),
      makeTranscript([...turnMessages, msg1, toolResultMsg, worker2Notice]),
    ).result();
    assert.equal(msg2.stopReason, "stop");
    assert.deepEqual(msg2.content, [{ type: "text", text: "steered-same-session" }]);
    assert.equal(newSessionCalls, 0);
    assert.equal(resumeCalls, 1);
    assert.equal(closeSessionCalls, 0);
    assert.equal(seenPrompts.length, 2);
    assert.equal(seenPrompts[0]?.sessionId, "0f683650-live");
    assert.equal(seenPrompts[1]?.sessionId, "0f683650-live");
    assert.equal(seenPrompts[1]?.text, "Background task completed: worker 2 (324c5bde)");
    assert.equal(seenPrompts[1]?.text.includes("<conversation_history>"), false);
    assert.equal(seenPrompts[1]?.text.includes("CUSTOM_SYS_SHOULD_NOT_REPEAT"), false);
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("forced new ACP session during image handoff seeds history, customSys, manifest, and inline images", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-img-fallback-"));
  const bridge = new AgyPiBridge("pi-img-fallback");
  bridge.setToolSource(() => [{ name: "read", description: "read file", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  const seenPrompts: Array<{
    sessionId: string;
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  let newSessionCalls = 0;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-fallback",
    getToolMode: () => "pi",
    cancelGraceMs: 10,
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => {
      let alive = true;
      return {
        get isAlive() {
          return alive;
        },
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          newSessionCalls += 1;
          return { sessionId: `fallback-sess-${newSessionCalls}` };
        },
        async resumeSession() {
          throw new Error("cannot resume disposed session");
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(sid, blocks, opts) {
          seenPrompts.push({ sessionId: sid, blocks });
          if (seenPrompts.length === 1) {
            opts?.onUpdate?.({
              sessionUpdate: "tool_call",
              toolCallId: "tc-img-fb",
              name: "pi__read",
              title: "pi__read",
              status: "in_progress",
            });
            const res = await fetch(bridge.url!, {
              method: "POST",
              headers: {
                "content-type": "application/json",
                "x-pi-bridge-token": "tok-fallback",
              },
              body: JSON.stringify({
                jsonrpc: "2.0",
                id: 1,
                method: "tools/call",
                params: { name: "pi__read", arguments: { path: "shot.png" } },
              }),
            });
            await res.json();
            opts?.onUpdate?.({
              sessionUpdate: "tool_call_update",
              toolCallId: "tc-img-fb",
              status: "completed",
            });
            // Never resolves so cancelGraceMs triggers hard client disposal -> forces resume/newSession fallback.
            return new Promise(() => {});
          }
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "recovered-with-context" },
          });
          return { stopReason: "end_turn", usage: { totalTokens: 250 } };
        },
        async dispose() {
          alive = false;
        },
      };
    },
  });

  const branchEntries: Array<Record<string, unknown>> = [
    { type: "message", message: { role: "user" } },
  ];
  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-img-fb",
    getBranchEntries: () => branchEntries as never,
    getAllEntries: () => branchEntries as never,
    replayStore: new AgyReplayStore(),
  });

  try {
    const messages: unknown[] = [
      {
        role: "system",
        content: "",
        sections: { project_context: "PROJECT_RULES_KEEP" },
        timestamp: 0,
      },
      { role: "user", content: "Build feature Y and inspect shot.png", timestamp: 1 },
    ];
    const msg1 = await streamSimple(testModel(), makeTranscript(messages)).result();
    assert.equal(msg1.stopReason, "toolUse");
    const toolCall = msg1.content.find((b) => b.type === "toolCall");
    assert.ok(toolCall && toolCall.type === "toolCall");

    const toolResultMsg = {
      role: "toolResult",
      toolCallId: toolCall.id,
      toolName: "read",
      content: [
        { type: "text", text: "Read image file [image/png]" },
        { type: "image", data: "ZmFsbGJhY2s=", mimeType: "image/png" },
      ],
      isError: false,
      timestamp: 2,
    };
    branchEntries.push(
      { type: "message", message: msg1 },
      { type: "message", message: toolResultMsg },
    );

    const msg2 = await streamSimple(
      testModel(),
      makeTranscript([...messages, msg1, toolResultMsg]),
    ).result();
    assert.equal(msg2.stopReason, "stop");
    assert.deepEqual(msg2.content, [{ type: "text", text: "recovered-with-context" }]);
    assert.equal(newSessionCalls, 2);
    assert.equal(seenPrompts[1]?.sessionId, "fallback-sess-2");
    const fallbackText = seenPrompts[1]?.blocks[0]?.text ?? "";
    assert.match(fallbackText, /^PROJECT_RULES_KEEP/);
    assert.match(fallbackText, /<conversation_history>/);
    assert.match(fallbackText, /Build feature Y and inspect shot\.png/);
    assert.match(fallbackText, /<\/conversation_history>/);
    assert.match(fallbackText, /1\. read \("shot\.png"\) — image\/png/);
    assert.deepEqual(seenPrompts[1]?.blocks[1], {
      type: "image",
      data: "ZmFsbGJhY2s=",
      mimeType: "image/png",
    });
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("large systemPromptAppend plus >200KB history stays within MAX_AGY_PROMPT_BYTES on main and ephemeral turns", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-budget-agents-"));
  const seenMainTexts: string[] = [];
  const seenEphemeralTexts: string[] = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: (opts) => {
      const isEphemeral = (opts.agentName ?? "").startsWith("pi-ephemeral-");
      let alive = true;
      return {
        get isAlive() {
          return alive;
        },
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: isEphemeral ? "eph-budget" : "main-budget" };
        },
        async resumeSession(rOpts) {
          return { sessionId: rOpts.sessionId };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async closeSession() {},
        async prompt(_sid, blocks, promptOpts) {
          const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
          if (isEphemeral) {
            seenEphemeralTexts.push(text);
          } else {
            seenMainTexts.push(text);
          }
          promptOpts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "ok" },
          });
          return { stopReason: "end_turn", usage: { totalTokens: 100 } };
        },
        async dispose() {
          alive = false;
        },
      };
    },
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-budget-main",
    getBranchEntries: () => [],
    getAllEntries: () => [],
    requireMatchingSessionId: () => true,
    replayStore: new AgyReplayStore(),
  });

  try {
    const bigSystem = `SYS_HEADER ${"A".repeat(20_000)} SYS_FOOTER`;
    const largeMessages: unknown[] = [
      {
        role: "system",
        content: "",
        sections: { project_context: bigSystem },
        timestamp: 0,
      },
      { role: "user", content: `OLD_HUGE_USER ${"U".repeat(110_000)}`, timestamp: 1 },
      {
        role: "assistant",
        content: [{ type: "text", text: `OLD_HUGE_ASSISTANT ${"R".repeat(110_000)}` }],
        api: "antigravity-acp",
        provider: "antigravity",
        model: "gemini-4-hydrogen",
        usage: {} as never,
        stopReason: "stop",
        timestamp: 2,
      },
      {
        role: "assistant",
        content: [{ type: "text", text: "RECENT_KEPT_TURN" }],
        api: "antigravity-acp",
        provider: "antigravity",
        model: "gemini-4-hydrogen",
        usage: {} as never,
        stopReason: "stop",
        timestamp: 3,
      },
      { role: "user", content: "FINAL_COMPLETE_LIVE_PROMPT", timestamp: 4 },
    ];

    const mainMsg = await streamSimple(testModel(), makeTranscript(largeMessages), {
      sessionId: "pi-budget-main",
    }).result();
    assert.equal(mainMsg.stopReason, "stop");
    assert.equal(seenMainTexts.length, 1);
    const mainText = seenMainTexts[0] ?? "";
    assert.ok(Buffer.byteLength(mainText, "utf8") <= MAX_AGY_PROMPT_BYTES);
    assert.match(mainText, /^SYS_HEADER/);
    assert.match(mainText, /SYS_FOOTER/);
    assert.match(mainText, /<\/conversation_history>/);
    assert.match(mainText, /RECENT_KEPT_TURN/);
    assert.match(mainText, /FINAL_COMPLETE_LIVE_PROMPT$/);

    const ephMsg = await streamSimple(testModel(), makeTranscript(largeMessages), {
      sessionId: "pi-budget-side",
    }).result();
    assert.equal(ephMsg.stopReason, "stop");
    assert.equal(seenEphemeralTexts.length, 1);
    const ephText = seenEphemeralTexts[0] ?? "";
    assert.ok(Buffer.byteLength(ephText, "utf8") <= MAX_AGY_PROMPT_BYTES);
    assert.match(ephText, /^SYS_HEADER/);
    assert.match(ephText, /SYS_FOOTER/);
    assert.match(ephText, /<\/conversation_history>/);
    assert.match(ephText, /RECENT_KEPT_TURN/);
    assert.match(ephText, /FINAL_COMPLETE_LIVE_PROMPT$/);
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("watchdog-style auxiliary turn sharing main sessionId isolates ACP + MCP bridge across tool waves", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-aux-watchdog-"));
  const mainBridge = new AgyPiBridge("pi-main-watchdog");
  mainBridge.setToolSource(() => [
    { name: "read", description: "Read", parameters: {} },
    { name: "bash", description: "Bash", parameters: {} },
  ]);
  mainBridge.refreshTools();
  await mainBridge.start();

  const mainCalls: string[] = [];
  let auxClientsCreated = 0;
  let auxBridgeUrl = "";
  let auxToolList: string[] = [];
  let auxClosed = false;
  let auxDisposed = false;
  let auxAgentDirExistsDuringPrompt = false;

  const postBridgeRpc = async (
    server: AcpHttpMcpServer,
    payload: Record<string, unknown>,
  ): Promise<Record<string, unknown>> => {
    const headers: Record<string, string> = { "content-type": "application/json" };
    for (const h of server.headers) {
      headers[h.name] = h.value;
    }
    const res = await fetch(server.url, {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
    });
    assert.equal(res.status, 200);
    return (await res.json()) as Record<string, unknown>;
  };

  const runtime = new AgyRuntime({
    cwd: "/work",
    bridge: mainBridge,
    agentsDir,
    getToolMode: () => "pi",
    checkBinary: async () => ({ binary: "/bin/agy", version: "1.5.27" }),
    createClient(opts) {
      const isAux = (opts.agentName ?? "").startsWith("pi-aux-");
      if (!isAux) {
        return {
          isAlive: true,
          async initialize() {
            return { protocolVersion: 1 };
          },
          async newSession() {
            return { sessionId: "conv-main-1" };
          },
          async resumeSession() {
            return { sessionId: "conv-main-1" };
          },
          async setConfigOption() {
            return {};
          },
          cancelSession() {},
          async closeSession() {},
          async prompt(_sid, blocks, promptOpts) {
            const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
            mainCalls.push(text);
            promptOpts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "MAIN_OK" },
            });
            return { stopReason: "end_turn" };
          },
          async dispose() {},
        };
      }

      auxClientsCreated += 1;
      let auxMcpServer: AcpHttpMcpServer | undefined;
      return {
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession(sessionOpts) {
          auxMcpServer = sessionOpts.mcpServers?.[0];
          assert.ok(auxMcpServer);
          assert.deepEqual(auxMcpServer._meta, { antigravity: { forceAllToolsEager: true } });
          auxBridgeUrl = auxMcpServer.url;
          auxAgentDirExistsDuringPrompt = fs.existsSync(path.join(agentsDir, opts.agentName ?? ""));
          return { sessionId: "conv-aux-1" };
        },
        async resumeSession() {
          throw new Error("auxiliary client must never resume");
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async closeSession() {
          auxClosed = true;
        },
        async prompt(_sid, _blocks, promptOpts) {
          assert.ok(auxMcpServer);
          await postBridgeRpc(auxMcpServer, {
            jsonrpc: "2.0",
            id: 1,
            method: "initialize",
            params: { protocolVersion: "2024-11-05" },
          });
          const listed = (await postBridgeRpc(auxMcpServer, {
            jsonrpc: "2.0",
            id: 2,
            method: "tools/list",
          })) as { result: { tools: Array<{ name: string }> } };
          auxToolList = listed.result.tools.map((t) => t.name).sort();

          const diffRes = (await postBridgeRpc(auxMcpServer, {
            jsonrpc: "2.0",
            id: 3,
            method: "tools/call",
            params: { name: "pi__watchdog_diff", arguments: { stat: true } },
          })) as { result: { content: Array<{ text: string }> } };
          assert.equal(diffRes.result.content[0]?.text, "1 file changed");

          const warnRes = (await postBridgeRpc(auxMcpServer, {
            jsonrpc: "2.0",
            id: 4,
            method: "tools/call",
            params: {
              name: "pi__watchdog_warn",
              arguments: { severity: "concern", summary: "missing test" },
            },
          })) as { result: { content: Array<{ text: string }> } };
          assert.equal(warnRes.result.content[0]?.text, "Watchdog warning recorded.");

          promptOpts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "WATCHDOG_DONE" },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {
          auxDisposed = true;
        },
      };
    },
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-main",
    getBranchEntries: () => [],
    requireMatchingSessionId: () => false,
    getMainToolNames: () => ["read", "bash", "edit", "write"],
    replayStore: new AgyReplayStore(),
  });

  try {
    // 1. Main turn establishes main conversation.
    const mainMsg = await streamSimple(
      testModel(),
      makeTranscript([
        {
          role: "system",
          content: "Main prompt",
          toolsAdded: [{ name: "read", description: "Read", parameters: {} }],
          timestamp: 0,
        },
        { role: "user", content: "edit app.ts", timestamp: 1 },
      ]),
      { sessionId: "pi-main" },
    ).result();
    assert.equal(mainMsg.stopReason, "stop");
    assert.equal(runtime.conversationId, "conv-main-1");

    // 2. Watchdog runs at agent_end sharing sessionId="pi-main" but declaring watchdog tools.
    const watchdogSys = {
      role: "system",
      content: "Watchdog instructions",
      toolsAdded: [
        { name: "read", description: "Read", parameters: {} },
        { name: "watchdog_diff", description: "Diff", parameters: {} },
        { name: "watchdog_warn", description: "Warn", parameters: {} },
      ],
      timestamp: 10,
    };
    const w1Messages: unknown[] = [
      watchdogSys,
      { role: "user", content: "<turn_delta>edited app.ts</turn_delta>", timestamp: 11 },
    ];
    const w1 = await streamSimple(testModel(), makeTranscript(w1Messages), {
      sessionId: "pi-main",
    }).result();
    assert.equal(w1.stopReason, "toolUse");
    const tc1 = w1.content.find((b) => b.type === "toolCall");
    assert.ok(tc1 && tc1.type === "toolCall");
    assert.equal(tc1.name, "watchdog_diff");
    assert.match(tc1.id, /^pi-aux-/);

    const w2Messages: unknown[] = [
      ...w1Messages,
      w1,
      {
        role: "toolResult",
        toolCallId: tc1.id,
        toolName: "watchdog_diff",
        content: [{ type: "text", text: "1 file changed" }],
        isError: false,
        timestamp: 12,
      },
    ];
    const w2 = await streamSimple(testModel(), makeTranscript(w2Messages), {
      sessionId: "pi-main",
    }).result();
    assert.equal(w2.stopReason, "toolUse");
    const tc2 = w2.content.find((b) => b.type === "toolCall");
    assert.ok(tc2 && tc2.type === "toolCall");
    assert.equal(tc2.name, "watchdog_warn");

    const w3Messages: unknown[] = [
      ...w2Messages,
      w2,
      {
        role: "toolResult",
        toolCallId: tc2.id,
        toolName: "watchdog_warn",
        content: [{ type: "text", text: "Watchdog warning recorded." }],
        isError: false,
        timestamp: 13,
      },
    ];
    const w3 = await streamSimple(testModel(), makeTranscript(w3Messages), {
      sessionId: "pi-main",
    }).result();
    assert.equal(w3.stopReason, "stop");
    assert.equal(w3.content[0]?.type === "text" ? w3.content[0].text : "", "WATCHDOG_DONE");

    assert.equal(auxClientsCreated, 1);
    assert.notEqual(auxBridgeUrl, mainBridge.url);
    assert.deepEqual(auxToolList, ["pi__read", "pi__watchdog_diff", "pi__watchdog_warn"]);
    assert.equal(auxAgentDirExistsDuringPrompt, true);
    assert.equal(auxClosed, true);
    assert.equal(auxDisposed, true);
    assert.equal(runtime.conversationId, "conv-main-1");
    assert.equal(mainCalls.length, 1);

    // Wait a tick for finally cleanup and verify no pi-aux-* agent dirs remain.
    await new Promise((r) => setTimeout(r, 20));
    assert.deepEqual(
      fs.readdirSync(agentsDir).filter((name) => name.startsWith("pi-aux-")),
      [],
    );
  } finally {
    await runtime.dispose();
    await mainBridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("auxiliary turn aborts cleanly during tool_wave (watchdog_ask yield) without leaking handles", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-aux-abort-"));
  let auxHttpErrorResult: boolean | undefined;
  let auxDisposed = false;
  let auxPromptFinished = false;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    checkBinary: async () => ({ binary: "/bin/agy", version: "1.5.27" }),
    createClient() {
      let auxMcpServer: AcpHttpMcpServer | undefined;
      return {
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession(sessionOpts) {
          auxMcpServer = sessionOpts.mcpServers?.[0];
          return { sessionId: "conv-aux-abort" };
        },
        async resumeSession() {
          throw new Error("must not resume");
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async closeSession() {},
        async prompt(_sid, _blocks, promptOpts) {
          try {
            assert.ok(auxMcpServer);
            const headers: Record<string, string> = { "content-type": "application/json" };
            for (const h of auxMcpServer.headers) {
              headers[h.name] = h.value;
            }
            const res = await fetch(auxMcpServer.url, {
              method: "POST",
              headers,
              body: JSON.stringify({
                jsonrpc: "2.0",
                id: 1,
                method: "tools/call",
                params: { name: "pi__watchdog_ask", arguments: { question: "Scope?" } },
              }),
            });
            const json = (await res.json()) as { result: { isError: boolean } };
            auxHttpErrorResult = json.result.isError;
            if (promptOpts?.signal?.aborted) {
              return { stopReason: "cancelled" };
            }
            return { stopReason: "end_turn" };
          } finally {
            auxPromptFinished = true;
          }
        },
        async dispose() {
          auxDisposed = true;
        },
      };
    },
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-main",
    getBranchEntries: () => [],
    getMainToolNames: () => ["read", "bash"],
    replayStore: new AgyReplayStore(),
  });

  try {
    const ac = new AbortController();
    const w1 = await streamSimple(
      testModel(),
      makeTranscript([
        {
          role: "system",
          content: "Watchdog prompt",
          toolsAdded: [{ name: "watchdog_ask", description: "Ask", parameters: {} }],
          timestamp: 0,
        },
        { role: "user", content: "review", timestamp: 1 },
      ]),
      { sessionId: "pi-main", signal: ac.signal },
    ).result();

    assert.equal(w1.stopReason, "toolUse");
    // Simulate watchdog_ask calling agent.abort() during tool execution before Wave 2.
    ac.abort();

    for (let i = 0; i < 50 && (!auxPromptFinished || !auxDisposed); i += 1) {
      await new Promise((r) => setTimeout(r, 10));
    }
    assert.equal(auxHttpErrorResult, true);
    assert.equal(auxPromptFinished, true);
    assert.equal(auxDisposed, true);
    assert.deepEqual(
      fs.readdirSync(agentsDir).filter((name) => name.startsWith("pi-aux-")),
      [],
    );
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("foreground subagent with different sessionId and tools routes to pi-aux while toolless side thread routes to pi-ephemeral", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-aux-vs-eph-"));
  const launched: Array<{ agentName: string; mcpCount: number }> = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    checkBinary: async () => ({ binary: "/bin/agy", version: "1.5.27" }),
    createClient(opts) {
      return {
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession(sessionOpts) {
          launched.push({
            agentName: opts.agentName ?? "",
            mcpCount: sessionOpts.mcpServers?.length ?? 0,
          });
          return { sessionId: `conv-${launched.length}` };
        },
        async resumeSession() {
          throw new Error("must not resume");
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async closeSession() {},
        async prompt(_sid, _blocks, promptOpts) {
          promptOpts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "OK" },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      };
    },
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-main",
    getBranchEntries: () => [],
    getMainToolNames: () => ["read", "grep", "edit"],
    replayStore: new AgyReplayStore(),
  });

  try {
    const childMsg = await streamSimple(
      testModel(),
      makeTranscript([
        {
          role: "system",
          content: "Child system prompt",
          toolsAdded: [
            { name: "read", description: "Read", parameters: {} },
            { name: "grep", description: "Grep", parameters: {} },
          ],
          timestamp: 0,
        },
        { role: "user", content: "find foo", timestamp: 1 },
      ]),
      { sessionId: "child-1" },
    ).result();
    assert.equal(childMsg.stopReason, "stop");

    const btwMsg = await streamSimple(
      testModel(),
      makeTranscript([
        { role: "system", content: "Side thread", timestamp: 0 },
        { role: "user", content: "quick question", timestamp: 1 },
      ]),
      { sessionId: "btw-1" },
    ).result();
    assert.equal(btwMsg.stopReason, "stop");

    assert.equal(launched.length, 2);
    assert.match(launched[0]?.agentName ?? "", /^pi-aux-/);
    assert.equal(launched[0]?.mcpCount, 1);
    assert.match(launched[1]?.agentName ?? "", /^pi-ephemeral-/);
    assert.equal(launched[1]?.mcpCount, 0);
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("streamSimple syncs prepareLoadout/codemode tools into main bridge and emits two text blocks for leading slash commands", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-loadout-"));
  const bridge = new AgyPiBridge("pi-loadout-test");
  bridge.setToolSource(() => [{ name: "read", description: "Static read", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  const seenToolsAtPrompt: Array<Array<{ name: string; description: string }>> = [];
  const seenPrompts: Array<Array<{ type: string; text?: string }>> = [];
  let sessionSeq = 0;
  let spawnCount = 0;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-loadout",
    getToolMode: () => "pi",
    checkBinary: async () => ({ binary: "/bin/agy", version: "1.5.27" }),
    createClient() {
      spawnCount += 1;
      return {
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          sessionSeq += 1;
          return { sessionId: `sess-${sessionSeq}` };
        },
        async resumeSession({ sessionId }) {
          return { sessionId };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async closeSession() {},
        async prompt(_sid, blocks, opts) {
          seenPrompts.push(blocks as Array<{ type: string; text?: string }>);
          const listRes = await fetch(bridge.url!, {
            method: "POST",
            headers: { "content-type": "application/json", "x-pi-bridge-token": "tok-loadout" },
            body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }),
          });
          const listJson = (await listRes.json()) as {
            result: { tools: Array<{ name: string; description: string }> };
          };
          seenToolsAtPrompt.push(listJson.result.tools);
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "done" },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      };
    },
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-loadout",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    // Turn 1: /swarm with custom system section + prepareLoadout rewritten codemode description (read hidden via toolsRemoved).
    const t1 = await streamSimple(
      testModel(),
      makeTranscript([
        {
          role: "system",
          content: "",
          sections: { custom: "<project_context>remember this</project_context>" },
          toolsAdded: [
            { name: "codemode", description: "Callable catalog: read, grep", parameters: {} },
            { name: "antigravity", description: "", parameters: {} },
          ],
          timestamp: 0,
        },
        { role: "user", content: "/swarm audit repo", timestamp: 1 },
      ]),
      { sessionId: "pi-loadout" },
    ).result();
    assert.equal(t1.stopReason, "stop");
    assert.deepEqual(seenPrompts[0], [
      { type: "text", text: "/swarm audit repo" },
      { type: "text", text: "<project_context>remember this</project_context>" },
    ]);
    assert.deepEqual(seenToolsAtPrompt[0], [
      {
        name: "pi__codemode",
        description: "Callable catalog: read, grep",
        inputSchema: {},
        _meta: { "antigravity/alwaysLoad": true },
      },
    ]);

    // Turn 2: prepareLoadout updates codemode catalog; single-process worker recycles so agy re-fetches tools/list.
    const t2 = await streamSimple(
      testModel(),
      makeTranscript([
        {
          role: "system",
          content: "",
          toolsAdded: [
            { name: "codemode", description: "Callable catalog: read, grep, bash", parameters: {} },
          ],
          timestamp: 0,
        },
        { role: "user", content: "/swarm audit repo", timestamp: 1 },
        {
          role: "assistant",
          content: [{ type: "text", text: "done" }],
          api: "antigravity-acp",
          provider: "antigravity",
          model: "gemini-4-hydrogen",
          usage: {} as never,
          stopReason: "stop",
          timestamp: 2,
        },
        { role: "user", content: "follow up", timestamp: 3 },
      ]),
      { sessionId: "pi-loadout" },
    ).result();
    assert.equal(t2.stopReason, "stop");
    assert.equal(spawnCount, 2);
    assert.deepEqual(seenToolsAtPrompt[1], [
      {
        name: "pi__codemode",
        description: "Callable catalog: read, grep, bash",
        inputSchema: {},
        _meta: { "antigravity/alwaysLoad": true },
      },
    ]);
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("transient NOT_FOUND (code 404) recovery: fail-fast on cold turn 1, retryable after progress, and non-empty tool-retry continuation", async () => {
  // 1. Cold Turn 1 immediate 404 (no prior turns, no tool activity) -> non-retryable, no persisted state.
  {
    const persisted: AgyConversationState[] = [];
    const runtime = new AgyRuntime({
      cwd: "/work",
      getToolMode: () => "native",
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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

const STALE_EXTENSION_CTX_ERROR =
  "This extension ctx is stale after session replacement or reload. Do not use a captured pi or command ctx after ctx.newSession(), ctx.fork(), ctx.switchSession(), or ctx.reload(). For newSession, fork, and switchSession, move post-replacement work into withSession and use the ctx passed to withSession. For reload, do not use the old ctx after await ctx.reload().";

function createStaleAwareExtensionHarness() {
  const flagValues = new Map<string, unknown>([["agy-tools", "agy"]]);
  const handlers = new Map<
    string,
    Array<(event: unknown, ctx: unknown) => Promise<unknown> | unknown>
  >();
  let activeTools: string[] = ["read", "bash"];
  let invalidated = false;

  const assertNotStale = () => {
    if (invalidated) throw new Error(STALE_EXTENSION_CTX_ERROR);
  };

  const mockPi = {
    registerFlag() {},
    getFlag(name: string) {
      return flagValues.get(name);
    },
    getAllTools() {
      assertNotStale();
      return [
        { name: "read", description: "Read", parameters: {} },
        { name: "bash", description: "Bash", parameters: {} },
        { name: "antigravity", description: "", parameters: {}, exposure: "model-only" },
      ];
    },
    getActiveTools() {
      assertNotStale();
      return [...activeTools];
    },
    setActiveTools(next: string[]) {
      assertNotStale();
      activeTools = [...next];
    },
    getCommands: () => [],
    registerProvider() {},
    registerTool() {},
    registerEntryRenderer() {},
    registerCommand() {},
    on(event: string, handler: (event: unknown, ctx: unknown) => Promise<unknown> | unknown) {
      const list = handlers.get(event) ?? [];
      list.push(handler);
      handlers.set(event, list);
    },
    appendEntry() {
      assertNotStale();
    },
  };

  const setStatusCalls: Array<string | undefined> = [];
  const workingMessageCalls: Array<string | undefined> = [];
  const notifyCalls: Array<{ message: string; level?: string }> = [];

  const mockCtx = {
    get hasUI() {
      assertNotStale();
      return true;
    },
    get cwd() {
      assertNotStale();
      return "/work";
    },
    get model() {
      assertNotStale();
      return { provider: "antigravity", id: "gemini-4-hydrogen" };
    },
    get sessionManager() {
      assertNotStale();
      return { getSessionId: () => "pi-stale-test", getBranch: () => [], getEntries: () => [] };
    },
    get ui() {
      assertNotStale();
      return {
        theme: { fg: (_level: string, text: string) => text },
        setStatus: (_id: string, text: string | undefined) => {
          assertNotStale();
          setStatusCalls.push(text);
        },
        setWorkingMessage: (message: string | undefined) => {
          assertNotStale();
          workingMessageCalls.push(message);
        },
        notify: (message: string, level?: string) => {
          assertNotStale();
          notifyCalls.push({ message, level });
        },
      };
    },
  };

  const emit = async (event: string, payload: unknown, ctx: unknown = mockCtx) => {
    for (const handler of handlers.get(event) ?? []) {
      await handler(payload, ctx);
    }
  };

  return {
    mockPi,
    mockCtx,
    emit,
    setInvalidated: (next: boolean) => {
      invalidated = next;
    },
    setStatusCalls,
    workingMessageCalls,
    notifyCalls,
  };
}

test("in-flight refreshUsageSummary aborts cleanly across session_shutdown and stale ctx without unhandled rejections", async () => {
  const unhandled: unknown[] = [];
  const onUnhandled = (reason: unknown) => unhandled.push(reason);
  process.on("unhandledRejection", onUnhandled);

  try {
    for (const outcome of ["resolve", "reject"] as const) {
      const harness = createStaleAwareExtensionHarness();
      let capturedSignal: AbortSignal | undefined;
      let resolveFetch!: (report: { groups: never[] }) => void;
      let rejectFetch!: (error: Error) => void;
      const warmupCalls: Array<AbortSignal | undefined> = [];

      const ext = createAntigravityExtension({
        fetchUsage: (opts) => {
          capturedSignal = opts?.signal;
          return new Promise((resolve, reject) => {
            resolveFetch = resolve;
            rejectFetch = reject;
          });
        },
        createRuntime: (deps) =>
          ({
            warmupClient: async (params?: { signal?: AbortSignal }) => {
              warmupCalls.push(params?.signal);
            },
            dispose: async () => {
              deps.onWorkingStatus?.(undefined);
            },
            invalidateConversation: async () => {},
            settleAfterAgentEnd: async () => {},
          }) as unknown as AgyRuntime,
      });

      ext(harness.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

      await harness.emit("session_start", {});
      assert.ok(capturedSignal);
      assert.equal(capturedSignal.aborted, false);
      const statusCallsBeforeShutdown = harness.setStatusCalls.length;

      await harness.emit("session_shutdown", {});
      harness.setInvalidated(true);
      assert.equal(capturedSignal.aborted, true);

      if (outcome === "resolve") {
        resolveFetch({ groups: [] });
      } else {
        rejectFetch(new Error("usage check aborted"));
      }
      await new Promise((r) => setTimeout(r, 15));

      assert.equal(harness.setStatusCalls.length, statusCallsBeforeShutdown);
      assert.equal(unhandled.length, 0);
      for (const sig of warmupCalls) {
        assert.equal(sig?.aborted, true);
      }
    }
  } finally {
    process.off("unhandledRejection", onUnhandled);
  }
});

test("agent_settled refreshUsageSummary tolerates stale ctx even without session_shutdown", async () => {
  const unhandled: unknown[] = [];
  const onUnhandled = (reason: unknown) => unhandled.push(reason);
  process.on("unhandledRejection", onUnhandled);

  try {
    const harness = createStaleAwareExtensionHarness();
    let resolveFetch!: (report: { groups: never[] }) => void;
    let fetchCount = 0;

    const ext = createAntigravityExtension({
      fetchUsage: () => {
        fetchCount += 1;
        if (fetchCount === 1) {
          return Promise.resolve({ groups: [] });
        }
        return new Promise((resolve) => {
          resolveFetch = resolve;
        });
      },
      createRuntime: () =>
        ({
          warmupClient: async () => {},
          dispose: async () => {},
          invalidateConversation: async () => {},
          settleAfterAgentEnd: async () => {},
        }) as unknown as AgyRuntime,
    });

    ext(harness.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);
    await harness.emit("session_start", {});
    await new Promise((r) => setTimeout(r, 10));

    await harness.emit("agent_settled", {});
    assert.equal(fetchCount, 1);
    harness.setInvalidated(true);
    await harness.emit("agent_settled", {});

    // Also verify in-flight fetch resolves after ctx is invalidated without session_shutdown.
    const harness2 = createStaleAwareExtensionHarness();
    let fetchCalls2 = 0;
    const ext2 = createAntigravityExtension({
      fetchUsage: () => {
        fetchCalls2 += 1;
        return new Promise((resolve) => {
          resolveFetch = resolve;
        });
      },
      createRuntime: () =>
        ({
          warmupClient: async () => {},
          dispose: async () => {},
          invalidateConversation: async () => {},
          settleAfterAgentEnd: async () => {},
        }) as unknown as AgyRuntime,
    });
    ext2(harness2.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);
    await harness2.emit("agent_settled", {}); // activeCtx is undefined -> no-op
    await harness2.emit("session_start", {});
    assert.equal(fetchCalls2, 1);
    const beforeCount = harness2.setStatusCalls.length;
    harness2.setInvalidated(true);
    resolveFetch({ groups: [] });
    await new Promise((r) => setTimeout(r, 15));

    assert.equal(harness2.setStatusCalls.length, beforeCount);
    assert.equal(unhandled.length, 0);
  } finally {
    process.off("unhandledRejection", onUnhandled);
  }
});

test("background warmup cancels on shutdown and session_shutdown awaits in-flight model_select dispose", async () => {
  const unhandled: unknown[] = [];
  const onUnhandled = (reason: unknown) => unhandled.push(reason);
  process.on("unhandledRejection", onUnhandled);

  try {
    const harness = createStaleAwareExtensionHarness();
    let warmupCount = 0;
    let resolveDispose!: () => void;
    let disposeFinished = false;
    let blockDispose = false;
    let runtimeCreated = false;

    const ext = createAntigravityExtension({
      fetchUsage: async () => ({ groups: [] }),
      createRuntime: (deps) => {
        runtimeCreated = true;
        return {
          warmupClient: async () => {
            warmupCount += 1;
          },
          dispose: async () => {
            if (blockDispose) {
              await new Promise<void>((resolve) => {
                resolveDispose = resolve;
              });
            }
            deps.onWorkingStatus?.(undefined);
            disposeFinished = true;
          },
          invalidateConversation: async () => {},
          settleAfterAgentEnd: async () => {},
        } as unknown as AgyRuntime;
      },
    });

    ext(harness.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

    // (a) session_shutdown before microtask prevents warmupClient from running.
    const startTask = harness.emit("session_start", {});
    const shutdownTask = harness.emit("session_shutdown", {});
    await Promise.all([startTask, shutdownTask]);
    await new Promise((r) => setTimeout(r, 15));
    assert.equal(warmupCount, 0);
    assert.equal(runtimeCreated, false);

    // (b) Re-start session, allow warmup to create runtime, switch model out (triggering async prev.dispose()),
    // then run session_shutdown and invalidate ctx while dispose() is in flight.
    harness.setInvalidated(false);
    await harness.emit("session_start", {});
    await new Promise((r) => setTimeout(r, 15));
    assert.equal(warmupCount, 1);
    assert.equal(runtimeCreated, true);

    blockDispose = true;
    await harness.emit(
      "model_select",
      {},
      {
        ...harness.mockCtx,
        hasUI: true,
        model: { provider: "other", id: "other-model" },
      },
    );

    let shutdownResolved = false;
    const shutdownPromise = harness.emit("session_shutdown", {}).then(() => {
      shutdownResolved = true;
    });
    harness.setInvalidated(true);
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(shutdownResolved, false);
    assert.equal(disposeFinished, false);

    resolveDispose();
    await shutdownPromise;
    assert.equal(shutdownResolved, true);
    assert.equal(disposeFinished, true);
    assert.equal(harness.workingMessageCalls.length, 0);
    assert.equal(unhandled.length, 0);
  } finally {
    process.off("unhandledRejection", onUnhandled);
  }
});

test("refreshModels uses 5s silent fallback for background refresh and full timeout + errors when forced", async () => {
  const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
  const agentDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-refresh-"));
  process.env.PI_CODING_AGENT_DIR = agentDir;

  try {
    const harness = createStaleAwareExtensionHarness();
    let registeredConfig:
      | {
          refreshModels?: (context: {
            allowNetwork: boolean;
            force: boolean;
            signal: AbortSignal;
          }) => Promise<Array<{ id: string }>>;
        }
      | undefined;
    const mockPi = {
      ...harness.mockPi,
      registerProvider(_id: string, config: typeof registeredConfig) {
        registeredConfig = config;
      },
    };

    const probeCalls: Array<{ timeoutMs?: number }> = [];
    let mode: "throw" | "empty" = "throw";

    const ext = createAntigravityExtension({
      probeModels: async (opts) => {
        probeCalls.push({ timeoutMs: opts?.timeoutMs });
        if (mode === "throw") throw new Error("agy models failed");
        return [];
      },
    });
    ext(mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

    const refreshModels = registeredConfig?.refreshModels;
    assert.ok(refreshModels);
    const controller = new AbortController();

    // Background refresh uses 5s timeout and swallows probe errors, returning cached models.
    const bgResult = await refreshModels({
      allowNetwork: true,
      force: false,
      signal: controller.signal,
    });
    assert.ok(bgResult.length > 0);
    assert.deepEqual(probeCalls, [{ timeoutMs: 5_000 }]);

    // Forced refresh (/agy-models) uses probeAgyModels default timeout and surfaces errors.
    probeCalls.length = 0;
    await assert.rejects(
      () => refreshModels({ allowNetwork: true, force: true, signal: controller.signal }),
      /agy models failed/,
    );
    assert.deepEqual(probeCalls, [{ timeoutMs: undefined }]);

    // Forced refresh returning [] also surfaces an explicit error instead of silently keeping stale models.
    mode = "empty";
    probeCalls.length = 0;
    await assert.rejects(
      () => refreshModels({ allowNetwork: true, force: true, signal: controller.signal }),
      /returned no models/,
    );
    assert.deepEqual(probeCalls, [{ timeoutMs: undefined }]);
  } finally {
    if (prevAgentDir === undefined) {
      delete process.env.PI_CODING_AGENT_DIR;
    } else {
      process.env.PI_CODING_AGENT_DIR = prevAgentDir;
    }
    fs.rmSync(agentDir, { recursive: true, force: true });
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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

test("session_start(reason: fork) uses ACP session/fork for /clone and falls back safely otherwise", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-fork-ext-"));
  const tmpSessionsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-fork-jsonl-"));

  function createForkExtensionHarness(initialBranch: unknown[], sessionId = "pi-clone-1") {
    const handlers = new Map<
      string,
      Array<(event: unknown, ctx: unknown) => Promise<unknown> | unknown>
    >();
    const branchEntries = [...initialBranch];
    let activeTools = ["read", "bash"];
    let registeredProvider:
      | {
          streamSimple: ReturnType<typeof createAntigravityStreamSimple>;
        }
      | undefined;

    const mockPi = {
      registerFlag() {},
      getFlag(name: string) {
        return name === "agy-tools" ? "agy" : undefined;
      },
      getAllTools: () => [
        { name: "read", description: "Read", parameters: {} },
        { name: "bash", description: "Bash", parameters: {} },
        { name: "antigravity", description: "", parameters: {}, exposure: "model-only" },
      ],
      getActiveTools: () => [...activeTools],
      setActiveTools: (next: string[]) => {
        activeTools = [...next];
      },
      getCommands: () => [],
      registerProvider(
        _id: string,
        config: { streamSimple: typeof createAntigravityStreamSimple },
      ) {
        registeredProvider = config as unknown as typeof registeredProvider;
      },
      registerTool() {},
      registerEntryRenderer() {},
      registerCommand() {},
      on(event: string, handler: (event: unknown, ctx: unknown) => Promise<unknown> | unknown) {
        const list = handlers.get(event) ?? [];
        list.push(handler);
        handlers.set(event, list);
      },
      appendEntry(customType: string, data: unknown) {
        branchEntries.push({
          type: "custom",
          id: `entry-${branchEntries.length + 1}`,
          parentId: null,
          customType,
          data,
        });
      },
    };

    const mockCtx = {
      hasUI: true,
      cwd: "/work",
      model: { provider: "antigravity", id: "gemini-4-hydrogen" },
      sessionManager: {
        getSessionId: () => sessionId,
        getBranch: () => branchEntries,
        getEntries: () => branchEntries,
      },
      ui: {
        theme: { fg: (_level: string, text: string) => text },
        setStatus() {},
        setWorkingMessage() {},
        notify() {},
      },
    };

    return {
      mockPi,
      mockCtx,
      branchEntries,
      getStreamSimple: () => registeredProvider?.streamSimple,
      emit: async (event: string, payload: unknown) => {
        for (const handler of handlers.get(event) ?? []) {
          await handler(payload, mockCtx);
        }
      },
    };
  }

  const parentState: AgyConversationState = {
    version: 1,
    kind: "conversation",
    sessionId: "pi-parent",
    conversationId: "agy-parent-1",
    cwd: "/work",
    turns: 2,
  };
  const parentEntries = [
    { type: "message", id: "u1", parentId: null, message: { role: "user" } },
    { type: "message", id: "a1", parentId: "u1", message: { role: "assistant" } },
    {
      type: "custom",
      id: "m1",
      parentId: "a1",
      customType: AGY_STATE_ENTRY_TYPE,
      data: parentState,
    },
  ];
  const cleanParentFile = path.join(tmpSessionsDir, "clean-parent.jsonl");
  fs.writeFileSync(
    cleanParentFile,
    [{ type: "session", version: 3, id: "pi-parent", cwd: "/work" }, ...parentEntries]
      .map((entry) => JSON.stringify(entry))
      .join("\n"),
  );
  const rewoundParentFile = path.join(tmpSessionsDir, "rewound-parent.jsonl");
  fs.writeFileSync(
    rewoundParentFile,
    [
      { type: "session", version: 3, id: "pi-parent", cwd: "/work" },
      ...parentEntries,
      { type: "message", id: "u2", parentId: "m1", message: { role: "user" } },
    ]
      .map((entry) => JSON.stringify(entry))
      .join("\n"),
  );

  try {
    // 1. Eager warmup forks during session_start(reason: "fork") and Turn 1 reuses forked session without seeding.
    {
      const calls: string[] = [];
      const prompts: Array<{ sessionId: string; text: string }> = [];
      const harness = createForkExtensionHarness(parentEntries, "pi-clone-eager");
      const ext = createAntigravityExtension({
        fetchUsage: async () => ({ groups: [] }),
        createRuntime: (deps) =>
          new AgyRuntime({
            ...deps,
            agentsDir,
            checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
            createClient: () => ({
              isAlive: true,
              async initialize() {
                calls.push("init");
                return {
                  protocolVersion: 1,
                  agentCapabilities: { sessionCapabilities: { fork: {} } },
                };
              },
              async newSession() {
                calls.push("new");
                return { sessionId: "agy-new-unexpected" };
              },
              async resumeSession(opts) {
                calls.push(`resume:${opts.sessionId}`);
                return { sessionId: opts.sessionId };
              },
              async forkSession(opts) {
                calls.push(`fork:${opts.sessionId}`);
                return { sessionId: "agy-forked-1" };
              },
              async setConfigOption() {
                return {};
              },
              cancelSession() {},
              async prompt(sid, blocks, opts) {
                const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
                prompts.push({ sessionId: sid, text });
                opts?.onUpdate?.({
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: "fork-ok" },
                });
                return { stopReason: "end_turn" };
              },
              async dispose() {},
            }),
          }),
      });
      ext(harness.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

      await harness.emit("session_start", {
        type: "session_start",
        reason: "fork",
        previousSessionFile: cleanParentFile,
      });
      await new Promise((r) => setTimeout(r, 25));
      assert.deepEqual(calls, ["init", "fork:agy-parent-1"]);
      const forkedMarker = harness.branchEntries.at(-1) as { data?: AgyConversationState };
      assert.equal(forkedMarker?.data?.conversationId, "agy-forked-1");
      assert.equal(forkedMarker?.data?.turns, 2);

      const streamSimple = harness.getStreamSimple();
      assert.ok(streamSimple);
      const res = await streamSimple(
        testModel(),
        makeTranscript([
          { role: "user", content: "old", timestamp: 1 },
          {
            role: "assistant",
            content: [{ type: "text", text: "old reply" }],
            api: "antigravity-acp",
            provider: "antigravity",
            model: "gemini-4-hydrogen",
            usage: {} as never,
            stopReason: "stop",
            timestamp: 2,
          },
          { role: "user", content: "follow-up on clone", timestamp: 3 },
        ]),
        { sessionId: "pi-clone-eager" },
      ).result();
      assert.equal(res.stopReason, "stop");
      await harness.emit("agent_end", {});
      assert.deepEqual(prompts, [{ sessionId: "agy-forked-1", text: "follow-up on clone" }]);
      const postTurnMarker = harness.branchEntries.at(-1) as { data?: AgyConversationState };
      assert.equal(postTurnMarker?.data?.turns, 3);
      await harness.emit("session_shutdown", {});
    }

    // 2. Turn 1 racing an in-flight background fork awaits warmup and reuses forked session without seeding.
    {
      let resolveFork!: (val: { sessionId: string }) => void;
      const prompts: Array<{ sessionId: string; text: string }> = [];
      let newCount = 0;
      const harness = createForkExtensionHarness(parentEntries, "pi-clone-inflight");
      const ext = createAntigravityExtension({
        fetchUsage: async () => ({ groups: [] }),
        createRuntime: (deps) =>
          new AgyRuntime({
            ...deps,
            agentsDir,
            checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
            createClient: () => ({
              isAlive: true,
              async initialize() {
                return {
                  protocolVersion: 1,
                  agentCapabilities: { sessionCapabilities: { fork: {} } },
                };
              },
              async newSession() {
                newCount += 1;
                return { sessionId: "agy-new-unexpected" };
              },
              async resumeSession(opts) {
                return { sessionId: opts.sessionId };
              },
              async forkSession() {
                return await new Promise<{ sessionId: string }>((resolve) => {
                  resolveFork = resolve;
                });
              },
              async setConfigOption() {
                return {};
              },
              cancelSession() {},
              async prompt(sid, blocks, opts) {
                const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
                prompts.push({ sessionId: sid, text });
                opts?.onUpdate?.({
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: "inflight-ok" },
                });
                return { stopReason: "end_turn" };
              },
              async dispose() {},
            }),
          }),
      });
      ext(harness.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

      await harness.emit("session_start", {
        type: "session_start",
        reason: "fork",
        previousSessionFile: cleanParentFile,
      });
      // Let microtask start warmupClient and enter forkSession before sending Turn 1.
      await Promise.resolve();
      await Promise.resolve();

      const streamSimple = harness.getStreamSimple();
      assert.ok(streamSimple);
      const turnPromise = streamSimple(
        testModel(),
        makeTranscript([
          { role: "user", content: "old", timestamp: 1 },
          {
            role: "assistant",
            content: [{ type: "text", text: "old reply" }],
            api: "antigravity-acp",
            provider: "antigravity",
            model: "gemini-4-hydrogen",
            usage: {} as never,
            stopReason: "stop",
            timestamp: 2,
          },
          { role: "user", content: "fast prompt", timestamp: 3 },
        ]),
        { sessionId: "pi-clone-inflight" },
      ).result();

      await new Promise((r) => setTimeout(r, 10));
      resolveFork({ sessionId: "agy-forked-inflight" });
      const res = await turnPromise;
      assert.equal(res.stopReason, "stop");
      assert.equal(newCount, 0);
      assert.deepEqual(prompts, [{ sessionId: "agy-forked-inflight", text: "fast prompt" }]);
      await harness.emit("session_shutdown", {});
    }

    // 3. Fork RPC failure (-32002) and rewound /fork parent both fall back cleanly to seeded newSession.
    for (const variant of ["fork-error", "rewound-parent"] as const) {
      let forkCount = 0;
      const prompts: Array<{ sessionId: string; text: string }> = [];
      const harness = createForkExtensionHarness(parentEntries, `pi-${variant}`);
      const ext = createAntigravityExtension({
        fetchUsage: async () => ({ groups: [] }),
        createRuntime: (deps) =>
          new AgyRuntime({
            ...deps,
            agentsDir,
            checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
            createClient: () => ({
              isAlive: true,
              async initialize() {
                return { protocolVersion: 1 };
              },
              async newSession() {
                return { sessionId: `agy-seeded-${variant}` };
              },
              async resumeSession(opts) {
                return { sessionId: opts.sessionId };
              },
              async forkSession() {
                forkCount += 1;
                throw Object.assign(new Error("Session not found (code -32002)"), {
                  code: -32002,
                });
              },
              async setConfigOption() {
                return {};
              },
              cancelSession() {},
              async prompt(sid, blocks, opts) {
                const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
                prompts.push({ sessionId: sid, text });
                opts?.onUpdate?.({
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: "fallback-ok" },
                });
                return { stopReason: "end_turn" };
              },
              async dispose() {},
            }),
          }),
      });
      ext(harness.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

      await harness.emit("session_start", {
        type: "session_start",
        reason: "fork",
        previousSessionFile: variant === "rewound-parent" ? rewoundParentFile : cleanParentFile,
      });
      await new Promise((r) => setTimeout(r, 20));
      const streamSimple = harness.getStreamSimple();
      assert.ok(streamSimple);
      const res = await streamSimple(
        testModel(),
        makeTranscript([
          { role: "user", content: "old", timestamp: 1 },
          {
            role: "assistant",
            content: [{ type: "text", text: "old reply" }],
            api: "antigravity-acp",
            provider: "antigravity",
            model: "gemini-4-hydrogen",
            usage: {} as never,
            stopReason: "stop",
            timestamp: 2,
          },
          { role: "user", content: "seeded fallback prompt", timestamp: 3 },
        ]),
        { sessionId: `pi-${variant}` },
      ).result();
      assert.equal(res.stopReason, "stop");
      assert.equal(forkCount, variant === "fork-error" ? 1 : 0);
      assert.equal(prompts[0]?.sessionId, `agy-seeded-${variant}`);
      assert.match(prompts[0]?.text ?? "", /<conversation_history>/);
      assert.match(prompts[0]?.text ?? "", /seeded fallback prompt$/);
      await harness.emit("session_shutdown", {});
    }
  } finally {
    fs.rmSync(agentsDir, { recursive: true, force: true });
    fs.rmSync(tmpSessionsDir, { recursive: true, force: true });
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
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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

test("bridged pi__read staged PDF, audio, and mixed image+PDF continuations preserve order across continuation and steering", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-staged-media-"));
  const bridge = new AgyPiBridge("pi-staged-media");
  bridge.setToolSource(() => [
    { name: "read", description: "read file", parameters: {} },
    { name: "bash", description: "run bash", parameters: {} },
  ]);
  bridge.refreshTools();
  await bridge.start();

  const seenPrompts: Array<
    ReadonlyArray<{
      type: string;
      text?: string;
      data?: string;
      mimeType?: string;
      resource?: { uri: string; mimeType?: string; blob?: string };
    }>
  > = [];
  const mcpResponses: Array<Array<{ type: string; text?: string }>> = [];
  let releasePrompt: (() => void) | undefined;
  let promptIndex = 0;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-media",
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "media-sess-1" };
      },
      async resumeSession() {
        return { sessionId: "media-sess-1" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {
        releasePrompt?.();
      },
      async prompt(_sid, blocks, opts) {
        promptIndex += 1;
        seenPrompts.push(blocks as (typeof seenPrompts)[number]);
        if (promptIndex === 1) {
          let aborted = Boolean(opts?.signal?.aborted);
          let releaseLocal: (() => void) | undefined;
          const finishPrompt = () => {
            aborted = true;
            releaseLocal?.();
          };
          releasePrompt = finishPrompt;
          opts?.signal?.addEventListener("abort", finishPrompt, { once: true });

          const invokeBridge = async (id: number, tool: string, args: Record<string, unknown>) => {
            opts?.onUpdate?.({
              sessionUpdate: "tool_call",
              toolCallId: `tc-${id}`,
              name: tool,
              title: tool,
              status: "in_progress",
            });
            const res = await fetch(bridge.url!, {
              method: "POST",
              headers: {
                "content-type": "application/json",
                "x-pi-bridge-token": "tok-media",
              },
              body: JSON.stringify({
                jsonrpc: "2.0",
                id,
                method: "tools/call",
                params: { name: tool, arguments: args },
              }),
            });
            const json = (await res.json()) as {
              result: { content: Array<{ type: string; text?: string }> };
            };
            mcpResponses.push(json.result.content);
            opts?.onUpdate?.({
              sessionUpdate: "tool_call_update",
              toolCallId: `tc-${id}`,
              status: "completed",
            });
            await new Promise((r) => setTimeout(r, 5));
          };

          await invokeBridge(1, "pi__read", { path: "docs/architecture.png" });
          await invokeBridge(2, "pi__read", { path: "docs/spec.pdf" });
          await invokeBridge(3, "pi__read", { path: "audio/beep.wav" });
          await invokeBridge(4, "pi__bash", { command: "echo ok" });

          if (!aborted) {
            await new Promise<void>((resolve) => {
              releaseLocal = resolve;
            });
          }
          return { stopReason: "cancelled" };
        }

        if (promptIndex === 2) {
          let aborted = Boolean(opts?.signal?.aborted);
          let releaseLocal: (() => void) | undefined;
          const finishPrompt = () => {
            aborted = true;
            releaseLocal?.();
          };
          releasePrompt = finishPrompt;
          opts?.signal?.addEventListener("abort", finishPrompt, { once: true });

          opts?.onUpdate?.({
            sessionUpdate: "tool_call",
            toolCallId: "tc-steer",
            name: "pi__read",
            title: "pi__read",
            status: "in_progress",
          });
          const res = await fetch(bridge.url!, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              "x-pi-bridge-token": "tok-media",
            },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 5,
              method: "tools/call",
              params: { name: "pi__read", arguments: { path: "docs/steered.pdf" } },
            }),
          });
          await res.json();
          opts?.onUpdate?.({
            sessionUpdate: "tool_call_update",
            toolCallId: "tc-steer",
            status: "completed",
          });
          if (!aborted) {
            await new Promise<void>((resolve) => {
              releaseLocal = resolve;
            });
          }
          return { stopReason: "cancelled" };
        }

        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "all-media-ok" },
        });
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-staged-media",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  const pdfBlock = {
    type: "resource" as const,
    resource: { uri: "file:///work/docs/spec.pdf", mimeType: "application/pdf", blob: "JVBERi0=" },
  };
  const wavBlock = { type: "audio" as const, data: "UklGRg==", mimeType: "audio/wav" };
  const steeredPdfBlock = {
    type: "resource" as const,
    resource: {
      uri: "file:///work/docs/steered.pdf",
      mimeType: "application/pdf",
      blob: "JVBERi0=",
    },
  };

  try {
    let messages: unknown[] = [{ role: "user", content: "inspect mixed media", timestamp: 1 }];
    let handledCalls = 0;
    let ts = 2;

    while (handledCalls < 4) {
      const msg = await streamSimple(testModel(), makeTranscript(messages)).result();
      assert.equal(msg.stopReason, "toolUse");
      const toolCalls = msg.content.filter((b) => b.type === "toolCall");
      assert.ok(toolCalls.length >= 1);

      const resultsForWave: unknown[] = [];
      for (const call of toolCalls) {
        assert.equal(call.type, "toolCall");
        handledCalls += 1;
        const callPath = typeof call.arguments.path === "string" ? call.arguments.path : undefined;
        if (callPath === "docs/architecture.png") {
          resultsForWave.push({
            role: "toolResult",
            toolCallId: call.id,
            toolName: "read",
            content: [
              { type: "text", text: "Read image file [image/jpeg]" },
              { type: "image", data: "aW1n", mimeType: "image/jpeg" },
            ],
            isError: false,
            timestamp: ts++,
          });
        } else if (callPath === "docs/spec.pdf") {
          assert.equal(
            runtime.stageToolMedia(call.id, {
              block: pdfBlock,
              mimeType: "application/pdf",
              byteLength: 5,
              kind: "pdf",
            }),
            true,
          );
          resultsForWave.push({
            role: "toolResult",
            toolCallId: call.id,
            toolName: "read",
            content: [{ type: "text", text: "Read PDF file [application/pdf] (5 B)" }],
            isError: false,
            timestamp: ts++,
          });
        } else if (callPath === "audio/beep.wav") {
          assert.equal(
            runtime.stageToolMedia(call.id, {
              block: wavBlock,
              mimeType: "audio/wav",
              byteLength: 4,
              kind: "audio",
            }),
            true,
          );
          resultsForWave.push({
            role: "toolResult",
            toolCallId: call.id,
            toolName: "read",
            content: [{ type: "text", text: "Read audio file [audio/wav] (4 B)" }],
            isError: false,
            timestamp: ts++,
          });
        } else {
          resultsForWave.push({
            role: "toolResult",
            toolCallId: call.id,
            toolName: "bash",
            content: [{ type: "text", text: "ok" }],
            isError: false,
            timestamp: ts++,
          });
        }
      }
      messages = [...messages, msg, ...resultsForWave];
    }

    assert.equal(
      runtime.stageToolMedia("unknown-call-id", {
        block: wavBlock,
        mimeType: "audio/wav",
        byteLength: 4,
        kind: "audio",
      }),
      false,
    );

    const msgAfterMixed = await streamSimple(testModel(), makeTranscript(messages)).result();
    assert.equal(msgAfterMixed.stopReason, "toolUse");
    assert.equal(seenPrompts.length, 2);
    assert.match(
      seenPrompts[1]?.[0]?.text ?? "",
      /1\. read \("docs\/architecture\.png"\) — image\/jpeg\n2\. read \("docs\/spec\.pdf"\) — application\/pdf\n3\. read \("audio\/beep\.wav"\) — audio\/wav/,
    );
    assert.deepEqual(seenPrompts[1]?.slice(1), [
      { type: "image", data: "aW1n", mimeType: "image/jpeg" },
      pdfBlock,
      wavBlock,
    ]);
    assert.ok(
      mcpResponses.some((blocks) =>
        blocks.some((b) =>
          (b.text ?? "").includes("1 media attachment(s) (application/pdf) delivered inline"),
        ),
      ),
    );

    // Steering right after a staged PDF read must still flush the staged attachment.
    const call2 = msgAfterMixed.content.find((b) => b.type === "toolCall");
    assert.ok(call2 && call2.type === "toolCall");
    assert.equal(
      runtime.stageToolMedia(call2.id, {
        block: steeredPdfBlock,
        mimeType: "application/pdf",
        byteLength: 5,
        kind: "pdf",
      }),
      true,
    );
    messages = [
      ...messages,
      msgAfterMixed,
      {
        role: "toolResult",
        toolCallId: call2.id,
        toolName: "read",
        content: [{ type: "text", text: "Read PDF file [application/pdf] (5 B)" }],
        isError: false,
        timestamp: ts++,
      },
      { role: "user", content: "focus on page 1", timestamp: ts++ },
    ];
    const msg3 = await streamSimple(testModel(), makeTranscript(messages)).result();
    assert.equal(msg3.stopReason, "stop");
    assert.equal(seenPrompts.length, 3);
    assert.match(
      seenPrompts[2]?.[0]?.text ?? "",
      /1\. read \("docs\/steered\.pdf"\) — application\/pdf/,
    );
    assert.match(seenPrompts[2]?.[0]?.text ?? "", /focus on page 1$/);
    assert.deepEqual(seenPrompts[2]?.slice(1), [steeredPdfBlock]);

    await runtime.settleAfterAgentEnd();
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("createAntigravityExtension tool_result hook stages verified media for pending bridged reads and bypasses excluded cases", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-ext-toolres-"));
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-ext-agents-"));
  const pdfBytes = Buffer.from("%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n");
  const pdfPath = path.join(tmpDir, "guide.pdf");
  fs.writeFileSync(pdfPath, pdfBytes);

  const hugePdfPath = path.join(tmpDir, "huge.pdf");
  const hugeFd = fs.openSync(hugePdfPath, "w");
  fs.writeSync(hugeFd, Buffer.from("%PDF-1.4\n"));
  fs.ftruncateSync(hugeFd, 21 * 1024 * 1024);
  fs.closeSync(hugeFd);

  const handlers = new Map<
    string,
    Array<(event: unknown, ctx: unknown) => Promise<unknown> | unknown>
  >();
  const flagValues = new Map<string, unknown>();
  let activeTools = ["read", "bash"];
  let registeredProvider:
    | {
        streamSimple: ReturnType<typeof createAntigravityStreamSimple>;
      }
    | undefined;
  let capturedBridge: AgyPiBridge | undefined;
  const seenPrompts: Array<ReadonlyArray<{ type: string; text?: string; resource?: unknown }>> = [];
  let releasePrompt1: (() => void) | undefined;
  let capturedToolCallId = "";

  const mockPi = {
    registerFlag() {},
    getFlag: (name: string) => flagValues.get(name),
    getAllTools: () => [
      { name: "read", description: "read file", parameters: {} },
      { name: "bash", description: "bash", parameters: {} },
    ],
    getActiveTools: () => [...activeTools],
    setActiveTools(next: string[]) {
      activeTools = [...next];
    },
    getCommands: () => [],
    registerProvider(_id: string, config: typeof registeredProvider) {
      registeredProvider = config;
    },
    registerTool() {},
    registerEntryRenderer() {},
    registerCommand() {},
    on(event: string, handler: (event: unknown, ctx: unknown) => Promise<unknown> | unknown) {
      const list = handlers.get(event) ?? [];
      list.push(handler);
      handlers.set(event, list);
    },
    appendEntry() {},
  };

  const mockCtx = {
    hasUI: true,
    cwd: tmpDir,
    model: { provider: "antigravity", id: "gemini-4-hydrogen", input: ["text", "image"] },
    sessionManager: {
      getSessionId: () => "pi-ext-toolres",
      getBranch: () => [],
      getEntries: () => [],
    },
    ui: {
      theme: { fg: (_level: string, text: string) => text },
      setStatus() {},
      setWorkingMessage() {},
      notify() {},
    },
  };

  const emitToolResult = async (event: Record<string, unknown>, ctx: unknown = mockCtx) => {
    const list = handlers.get("tool_result") ?? [];
    assert.equal(list.length, 1);
    return await list[0]!(event, ctx);
  };

  const ext = createAntigravityExtension({
    fetchUsage: async () => ({ groups: [] }),
    createRuntime: (deps) => {
      capturedBridge = deps.bridge;
      return new AgyRuntime({
        ...deps,
        agentsDir,
        checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
        createClient: () => ({
          isAlive: true,
          async initialize() {
            return { protocolVersion: 1 };
          },
          async newSession() {
            return { sessionId: "ext-media-sess" };
          },
          async resumeSession() {
            return { sessionId: "ext-media-sess" };
          },
          async setConfigOption() {
            return {};
          },
          cancelSession() {
            releasePrompt1?.();
          },
          async prompt(_sid, blocks, opts) {
            seenPrompts.push(blocks as (typeof seenPrompts)[number]);
            if (seenPrompts.length === 1) {
              opts?.signal?.addEventListener("abort", () => releasePrompt1?.(), { once: true });
              opts?.onUpdate?.({
                sessionUpdate: "tool_call",
                toolCallId: "tc-ext-1",
                name: "pi__read",
                title: "pi__read",
                status: "in_progress",
              });
              const res = await fetch(capturedBridge!.url!, {
                method: "POST",
                headers: {
                  "content-type": "application/json",
                  "x-pi-bridge-token": deps.bridgeToken ?? "",
                },
                body: JSON.stringify({
                  jsonrpc: "2.0",
                  id: 1,
                  method: "tools/call",
                  params: { name: "pi__read", arguments: { path: "guide.pdf" } },
                }),
              });
              await res.json();
              opts?.onUpdate?.({
                sessionUpdate: "tool_call_update",
                toolCallId: "tc-ext-1",
                status: "completed",
              });
              await new Promise<void>((resolve) => {
                releasePrompt1 = resolve;
              });
              return { stopReason: "cancelled" };
            }
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "ext-pdf-ok" },
            });
            return { stopReason: "end_turn" };
          },
          async dispose() {},
        }),
      });
    },
  });

  ext(mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

  try {
    flagValues.set("agy-tools", "pi");
    for (const handler of handlers.get("before_agent_start") ?? []) {
      await handler({ systemPromptOptions: { skills: [] } }, mockCtx);
    }
    const streamSimple = registeredProvider?.streamSimple;
    assert.ok(streamSimple);

    const model = testModel();
    let messages: unknown[] = [{ role: "user", content: "read guide.pdf", timestamp: 1 }];
    const msg1 = await streamSimple(model, makeTranscript(messages), {
      sessionId: "pi-ext-toolres",
    }).result();
    const call = msg1.content.find((b) => b.type === "toolCall");
    assert.ok(call && call.type === "toolCall");
    capturedToolCallId = call.id;

    // Excluded cases must all return undefined without modifying content.
    assert.equal(
      await emitToolResult({
        toolCallId: "not-pending",
        toolName: "read",
        input: { path: "guide.pdf" },
        content: [{ type: "text", text: "%PDF-1.4..." }],
        isError: false,
      }),
      undefined,
    );
    assert.equal(
      await emitToolResult({
        toolCallId: capturedToolCallId,
        toolName: "read",
        input: { path: "guide.pdf", offset: 1, limit: 10 },
        content: [{ type: "text", text: "%PDF-1.4..." }],
        isError: false,
      }),
      undefined,
    );
    assert.equal(
      await emitToolResult({
        toolCallId: capturedToolCallId,
        toolName: "read",
        parentToolCallId: "codemode-parent-1",
        input: { path: "guide.pdf" },
        content: [{ type: "text", text: "%PDF-1.4..." }],
        isError: false,
      }),
      undefined,
    );
    assert.equal(
      await emitToolResult({
        toolCallId: capturedToolCallId,
        toolName: "read",
        input: { path: "guide.pdf" },
        content: [{ type: "text", text: "error" }],
        isError: true,
      }),
      undefined,
    );
    assert.equal(
      await emitToolResult({
        toolCallId: capturedToolCallId,
        toolName: "read",
        input: { path: "guide.pdf" },
        content: [{ type: "image", data: "aW1n", mimeType: "image/png" }],
        isError: false,
      }),
      undefined,
    );
    assert.equal(
      await emitToolResult(
        {
          toolCallId: capturedToolCallId,
          toolName: "read",
          input: { path: "guide.pdf" },
          content: [{ type: "text", text: "%PDF-1.4..." }],
          isError: false,
        },
        { ...mockCtx, model: { provider: "openai", id: "gpt-4o", input: ["text", "image"] } },
      ),
      undefined,
    );

    // Oversized pending read returns a clean notice with details cleared and does NOT stage.
    const hugeRes = (await emitToolResult({
      toolCallId: capturedToolCallId,
      toolName: "read",
      input: { path: "huge.pdf" },
      content: [{ type: "text", text: "%PDF-1.4..." }],
      details: { truncation: { truncated: true } },
      isError: false,
    })) as { content?: Array<{ type: string; text?: string }>; details?: unknown };
    assert.ok(hugeRes);
    assert.deepEqual(hugeRes.details, {});
    assert.match(hugeRes.content?.[0]?.text ?? "", /exceeds Antigravity ACP 20 MB/);

    // Valid pending bridged PDF read strips raw dump, clears details, and stages for Wave 2.
    const replaced = (await emitToolResult({
      toolCallId: capturedToolCallId,
      toolName: "read",
      input: { path: "guide.pdf" },
      content: [{ type: "text", text: "%PDF-1.4 raw binary dump..." }],
      details: { truncation: { truncated: true } },
      isError: false,
    })) as { content?: Array<{ type: string; text?: string }>; details?: unknown };
    assert.ok(replaced);
    assert.deepEqual(replaced.details, {});
    assert.match(replaced.content?.[0]?.text ?? "", /^Read PDF file \[application\/pdf\] \(/);

    messages = [
      ...messages,
      msg1,
      {
        role: "toolResult",
        toolCallId: capturedToolCallId,
        toolName: "read",
        content: replaced.content,
        isError: false,
        timestamp: 2,
      },
    ];
    const msg2 = await streamSimple(model, makeTranscript(messages), {
      sessionId: "pi-ext-toolres",
    }).result();
    assert.equal(msg2.stopReason, "stop");
    assert.equal(seenPrompts.length, 2);
    assert.deepEqual(seenPrompts[1]?.[1], {
      type: "resource",
      resource: {
        uri: new URL(`file://${pdfPath}`).href,
        mimeType: "application/pdf",
        blob: pdfBytes.toString("base64"),
      },
    });
  } finally {
    for (const handler of handlers.get("session_shutdown") ?? []) {
      await handler({}, mockCtx);
    }
    fs.rmSync(tmpDir, { recursive: true, force: true });
    fs.rmSync(agentsDir, { recursive: true, force: true });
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
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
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

test("Turn 2+ forwards mid-conversation codemode section updates only in acp:pi mode without repeating Turn 1 system prompt", async () => {
  for (const mode of ["pi", "native"] as const) {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), `pi-agy-codemode-${mode}-`));
    const seenPrompts: Array<Array<{ type: string; text?: string }>> = [];
    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      getToolMode: () => mode,
      checkBinary: async () => ({ binary: "agy", version: "1.5.27" }),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: `sess-${mode}` };
        },
        async resumeSession() {
          return { sessionId: `sess-${mode}` };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, blocks, opts) {
          seenPrompts.push(blocks as Array<{ type: string; text?: string }>);
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "ok" },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => `pi-codemode-${mode}`,
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });

    try {
      const sysTurn1 = {
        role: "system",
        content: "",
        sections: {
          customRule: "TURN1_CUSTOM_RULE",
          codemode: "<codemode>\ninitial tools\n</codemode>",
        },
        timestamp: 0,
      };
      const user1 = { role: "user", content: "first", timestamp: 1 };
      const msg1 = await streamSimple(testModel(), makeTranscript([sysTurn1, user1])).result();
      assert.equal(msg1.stopReason, "stop");

      // Turn 2 without trailing system delta: never repeat Turn 1 system prompt.
      const user2 = { role: "user", content: "second", timestamp: 2 };
      const msg2 = await streamSimple(
        testModel(),
        makeTranscript([sysTurn1, user1, msg1, user2]),
      ).result();
      assert.equal(msg2.stopReason, "stop");

      // Turn 3 with trailing codemode section update after background MCP connect.
      const sysUpdate = {
        role: "system",
        content: "",
        sections: {
          mcp_servers: null,
          codemode: "<codemode>\nconnected: docs\n</codemode>",
        },
        timestamp: 3,
      };
      const user3 = { role: "user", content: "third", timestamp: 4 };
      const msg3 = await streamSimple(
        testModel(),
        makeTranscript([sysTurn1, user1, msg1, user2, msg2, sysUpdate, user3]),
      ).result();
      assert.equal(msg3.stopReason, "stop");

      const p1 = seenPrompts[0]?.[0]?.text ?? "";
      const p2 = seenPrompts[1]?.[0]?.text ?? "";
      const p3 = seenPrompts[2]?.[0]?.text ?? "";

      assert.match(p1, /TURN1_CUSTOM_RULE/);
      assert.equal(p2, "second");
      assert.equal(p3.includes("TURN1_CUSTOM_RULE"), false);
      if (mode === "pi") {
        assert.match(p1, /initial tools/);
        assert.match(p3, /Updated system prompt section "codemode":/);
        assert.match(p3, /connected: docs/);
        assert.match(p3, /Removed system prompt section "mcp_servers"\./);
      } else {
        assert.equal(p1.includes("initial tools"), false);
        assert.equal(p3, "third");
      }
    } finally {
      await runtime.dispose();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }
});

test("agy 1.5.28 per-turn session/fork supports /fork, /tree rewinds, retry reuse, and -32602 fallback", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-perturn-agents-"));
  const tmpSessionsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-perturn-jsonl-"));

  try {
    // 1. Runtime persists lastMessageId on completed turns, omits it on aborted turns,
    // lazily per-turn forks on /tree rewind (both marker leaf & assistant leaf),
    // reuses the forked session across transient autoRetry, and falls back to seeded
    // newSession on -32602 without killing the warm single-process ACP server.
    const persisted: AgyConversationState[] = [];
    const forkCalls: Array<{ sessionId: string; messageId?: string }> = [];
    const newCalls: string[] = [];
    const prompts: Array<{ sessionId: string; text: string }> = [];
    let forkSeq = 0;
    let newSeq = 0;
    let failNextForkPromptOnce = false;
    let rejectForkWithInvalidParams = false;
    let clientCreates = 0;

    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      getToolMode: () => "native",
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      onPersistedState: (s) => persisted.push(s),
      createClient: () => {
        clientCreates += 1;
        let alive = true;
        return {
          get isAlive() {
            return alive;
          },
          async initialize() {
            return {
              protocolVersion: 1,
              agentCapabilities: { sessionCapabilities: { fork: {} } },
            };
          },
          async newSession() {
            newSeq += 1;
            const id = `agy-new-${newSeq}`;
            newCalls.push(id);
            return { sessionId: id };
          },
          async resumeSession(opts) {
            return { sessionId: opts.sessionId };
          },
          async forkSession(opts) {
            forkCalls.push({ sessionId: opts.sessionId, messageId: opts.messageId });
            if (rejectForkWithInvalidParams) {
              throw Object.assign(
                new Error('fork point message "step-2" is not a message of this agent'),
                { code: ACP_INVALID_PARAMS_CODE },
              );
            }
            forkSeq += 1;
            return { sessionId: `agy-fork-${forkSeq}` };
          },
          async setConfigOption() {
            return {};
          },
          cancelSession() {},
          async closeSession() {},
          async prompt(sid, blocks, opts) {
            const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
            prompts.push({ sessionId: sid, text });
            if (text === "abort-me") {
              opts?.onUpdate?.({
                sessionUpdate: "agent_thought_chunk",
                content: { type: "text", text: "partial thought" },
                messageId: "step-aborted",
              });
              return { stopReason: "cancelled" };
            }
            if (failNextForkPromptOnce && sid.startsWith("agy-fork-")) {
              failNextForkPromptOnce = false;
              opts?.onUpdate?.({
                sessionUpdate: "agent_message_chunk",
                content: {
                  type: "text",
                  text: "⚠ Our servers are experiencing high traffic right now, please try again.",
                },
              });
              return { stopReason: "end_turn" };
            }
            const stepNum = prompts.length * 3;
            opts?.onUpdate?.({
              sessionUpdate: "agent_thought_chunk",
              content: { type: "text", text: "thinking" },
              messageId: `step-${stepNum - 1}`,
            });
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: `reply:${sid}:${text}` },
              messageId: `step-${stepNum}`,
            });
            return { stopReason: "end_turn" };
          },
          async dispose() {
            alive = false;
          },
        };
      },
    });

    const allEntries: Array<Record<string, unknown>> = [];
    let branchEntries: Array<Record<string, unknown>> = [];
    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-tree",
      getBranchEntries: () => branchEntries as never,
      getAllEntries: () => allEntries as never,
      requireMatchingSessionId: () => true,
      replayStore: new AgyReplayStore(),
    });

    try {
      // Turn 1 -> persists lastMessageId = "step-3"
      const u1Entry = { type: "message", id: "u1", parentId: null, message: { role: "user" } };
      branchEntries = [u1Entry];
      allEntries.push(u1Entry);
      const t1 = await streamSimple(
        testModel(),
        makeTranscript([{ role: "user", content: "turn-1", timestamp: 1 }]),
        { sessionId: "pi-tree" },
      ).result();
      assert.equal(t1.stopReason, "stop");
      assert.equal(persisted[0]?.conversationId, "agy-new-1");
      assert.equal(persisted[0]?.lastMessageId, "step-3");
      const a1Entry = { type: "message", id: "a1", parentId: "u1", message: { role: "assistant" } };
      const st1Entry = {
        type: "custom",
        id: "st1",
        parentId: "a1",
        customType: AGY_STATE_ENTRY_TYPE,
        data: persisted[0],
      };
      allEntries.push(a1Entry, st1Entry);
      branchEntries = [u1Entry, a1Entry, st1Entry];

      // Turn 2 -> persists lastMessageId = "step-6"
      const u2Entry = { type: "message", id: "u2", parentId: "st1", message: { role: "user" } };
      allEntries.push(u2Entry);
      branchEntries = [...branchEntries, u2Entry];
      const t2 = await streamSimple(
        testModel(),
        makeTranscript([
          { role: "user", content: "turn-1", timestamp: 1 },
          t1,
          { role: "user", content: "turn-2", timestamp: 2 },
        ]),
        { sessionId: "pi-tree" },
      ).result();
      assert.equal(t2.stopReason, "stop");
      assert.equal(persisted[1]?.lastMessageId, "step-6");
      const a2Entry = { type: "message", id: "a2", parentId: "u2", message: { role: "assistant" } };
      const st2Entry = {
        type: "custom",
        id: "st2",
        parentId: "a2",
        customType: AGY_STATE_ENTRY_TYPE,
        data: persisted[1],
      };
      allEntries.push(a2Entry, st2Entry);
      branchEntries = [...branchEntries, a2Entry, st2Entry];

      // Aborted Turn 3 -> does NOT record lastMessageId
      const t3Aborted = await streamSimple(
        testModel(),
        makeTranscript([
          { role: "user", content: "turn-1", timestamp: 1 },
          t1,
          { role: "user", content: "turn-2", timestamp: 2 },
          t2,
          { role: "user", content: "abort-me", timestamp: 3 },
        ]),
        { sessionId: "pi-tree" },
      ).result();
      assert.equal(t3Aborted.stopReason, "aborted");
      assert.equal(persisted[2]?.turns, 3);
      assert.equal(persisted[2]?.lastMessageId, undefined);

      // /tree rewind to assistant leaf a1 (does NOT issue RPC during invalidateConversation)
      await runtime.invalidateConversation();
      assert.equal(forkCalls.length, 0);

      // Next user message on rewound branch triggers lazy per-turn fork at step-3,
      // fails transiently once, and Pi autoRetry reuses the SAME forked session (no duplicate fork).
      const u2Alt = { type: "message", id: "u2-alt", parentId: "a1", message: { role: "user" } };
      branchEntries = [u1Entry, a1Entry, u2Alt];
      failNextForkPromptOnce = true;

      const t2AltFail = await streamSimple(
        testModel(),
        makeTranscript([
          { role: "user", content: "turn-1", timestamp: 1 },
          t1,
          { role: "user", content: "turn-2-alt", timestamp: 4 },
        ]),
        { sessionId: "pi-tree" },
      ).result();
      assert.equal(t2AltFail.stopReason, "error");
      assert.equal(forkCalls.length, 1);
      assert.deepEqual(forkCalls[0], { sessionId: "agy-new-1", messageId: "step-3" });
      // Forked prompt must NOT re-seed <conversation_history>.
      assert.equal(prompts.at(-1)?.sessionId, "agy-fork-1");
      assert.equal(prompts.at(-1)?.text, "turn-2-alt");

      const t2AltRetry = await streamSimple(
        testModel(),
        makeTranscript([
          { role: "user", content: "turn-1", timestamp: 1 },
          t1,
          { role: "user", content: "turn-2-alt", timestamp: 4 },
        ]),
        { sessionId: "pi-tree" },
      ).result();
      assert.equal(t2AltRetry.stopReason, "stop");
      assert.equal(forkCalls.length, 1, "transient retry must reuse already-forked session");
      assert.equal(prompts.at(-1)?.sessionId, "agy-fork-1");
      assert.equal(prompts.at(-1)?.text, "turn-2-alt");
      assert.equal(persisted[3]?.conversationId, "agy-fork-1");
      assert.equal(persisted[3]?.turns, 2);

      // /tree rewind again, now server rejects fork with -32602 -> keep warm client and fall back to seeded newSession.
      await runtime.invalidateConversation();
      rejectForkWithInvalidParams = true;
      branchEntries = [
        u1Entry,
        a1Entry,
        st1Entry,
        { ...u2Alt, id: "u2-fallback", parentId: "st1" },
      ];
      const t2Fallback = await streamSimple(
        testModel(),
        makeTranscript([
          { role: "user", content: "turn-1", timestamp: 1 },
          t1,
          { role: "user", content: "turn-2-fallback", timestamp: 5 },
        ]),
        { sessionId: "pi-tree" },
      ).result();
      assert.equal(t2Fallback.stopReason, "stop");
      assert.equal(
        clientCreates,
        1,
        "warm single-process client must survive -32602 fork fallback",
      );
      assert.equal(newCalls.length, 2);
      assert.equal(prompts.at(-1)?.sessionId, "agy-new-2");
      assert.match(prompts.at(-1)?.text ?? "", /<conversation_history>/);
      assert.match(prompts.at(-1)?.text ?? "", /turn-2-fallback/);
    } finally {
      await runtime.dispose();
    }

    // 2. Cross-session /fork mid-conversation (parent advanced beyond st1) passes messageId through warmupClient
    // and preserves lastMessageId in the forked session's persisted antigravity-state.
    const parentSt1: AgyConversationState = {
      version: 1,
      kind: "conversation",
      sessionId: "pi-parent",
      conversationId: "agy-parent-1",
      cwd: "/work",
      turns: 1,
      lastMessageId: "step-2",
    };
    const parentEntries = [
      { type: "message", id: "u1", parentId: null, message: { role: "user" } },
      { type: "message", id: "a1", parentId: "u1", message: { role: "assistant" } },
      {
        type: "custom",
        id: "m1",
        parentId: "a1",
        customType: AGY_STATE_ENTRY_TYPE,
        data: parentSt1,
      },
      { type: "message", id: "u2", parentId: "m1", message: { role: "user" } },
      { type: "message", id: "a2", parentId: "u2", message: { role: "assistant" } },
      {
        type: "custom",
        id: "m2",
        parentId: "a2",
        customType: AGY_STATE_ENTRY_TYPE,
        data: { ...parentSt1, turns: 2, lastMessageId: "step-5" },
      },
    ];
    const parentFile = path.join(tmpSessionsDir, "mid-fork-parent.jsonl");
    fs.writeFileSync(
      parentFile,
      [{ type: "session", version: 3, id: "pi-parent", cwd: "/work" }, ...parentEntries]
        .map((entry) => JSON.stringify(entry))
        .join("\n"),
    );

    const handlers = new Map<
      string,
      Array<(event: unknown, ctx: unknown) => Promise<unknown> | unknown>
    >();
    const childBranch: Array<Record<string, unknown>> = [...parentEntries.slice(0, 3)];
    const seenForks: Array<{ sessionId: string; messageId?: string }> = [];
    const seenChildPrompts: Array<{ sessionId: string; text: string }> = [];
    let registeredProvider:
      | { streamSimple: ReturnType<typeof createAntigravityStreamSimple> }
      | undefined;

    const mockPi = {
      registerFlag() {},
      getFlag: (name: string) => (name === "agy-tools" ? "agy" : undefined),
      getAllTools: () => [
        { name: "antigravity", description: "", parameters: {}, exposure: "model-only" },
      ],
      getActiveTools: () => [],
      setActiveTools() {},
      getCommands: () => [],
      registerProvider(
        _id: string,
        config: { streamSimple: typeof createAntigravityStreamSimple },
      ) {
        registeredProvider = config as unknown as typeof registeredProvider;
      },
      registerTool() {},
      registerEntryRenderer() {},
      registerCommand() {},
      on(event: string, handler: (event: unknown, ctx: unknown) => Promise<unknown> | unknown) {
        const list = handlers.get(event) ?? [];
        list.push(handler);
        handlers.set(event, list);
      },
      appendEntry(customType: string, data: unknown) {
        childBranch.push({
          type: "custom",
          id: `child-${childBranch.length + 1}`,
          parentId: "m1",
          customType,
          data,
        });
      },
    };
    const mockCtx = {
      hasUI: true,
      cwd: "/work",
      model: { provider: "antigravity", id: "gemini-4-hydrogen" },
      sessionManager: {
        getSessionId: () => "pi-mid-fork-child",
        getBranch: () => childBranch,
        getEntries: () => childBranch,
      },
      ui: {
        theme: { fg: (_level: string, text: string) => text },
        setStatus() {},
        setWorkingMessage() {},
        notify() {},
      },
    };

    const ext = createAntigravityExtension({
      fetchUsage: async () => ({ groups: [] }),
      createRuntime: (deps) =>
        new AgyRuntime({
          ...deps,
          agentsDir,
          checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
          createClient: () => ({
            isAlive: true,
            async initialize() {
              return {
                protocolVersion: 1,
                agentCapabilities: { sessionCapabilities: { fork: {} } },
              };
            },
            async newSession() {
              return { sessionId: "unexpected-new" };
            },
            async resumeSession(opts) {
              return { sessionId: opts.sessionId };
            },
            async forkSession(opts) {
              seenForks.push({ sessionId: opts.sessionId, messageId: opts.messageId });
              return { sessionId: "agy-mid-forked-1" };
            },
            async setConfigOption() {
              return {};
            },
            cancelSession() {},
            async prompt(sid, blocks, opts) {
              seenChildPrompts.push({
                sessionId: sid,
                text: blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n"),
              });
              opts?.onUpdate?.({
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: "child-ok" },
                messageId: "step-5",
              });
              return { stopReason: "end_turn" };
            },
            async dispose() {},
          }),
        }),
    });
    ext(mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

    for (const h of handlers.get("session_start") ?? []) {
      await h({ type: "session_start", reason: "fork", previousSessionFile: parentFile }, mockCtx);
    }
    await new Promise((r) => setTimeout(r, 40));

    assert.deepEqual(seenForks, [{ sessionId: "agy-parent-1", messageId: "step-2" }]);
    const forkedStateEntry = childBranch.at(-1) as { data?: AgyConversationState } | undefined;
    assert.deepEqual(forkedStateEntry?.data, {
      version: 1,
      kind: "conversation",
      sessionId: "pi-mid-fork-child",
      conversationId: "agy-mid-forked-1",
      cwd: "/work",
      turns: 1,
      lastMessageId: "step-2",
    });

    const childMsg = await registeredProvider!
      .streamSimple(
        testModel(),
        makeTranscript([
          { role: "user", content: "turn-1", timestamp: 1 },
          {
            role: "assistant",
            content: [{ type: "text", text: "reply-1" }],
            api: "antigravity-acp",
            provider: "antigravity",
            model: "gemini-4-hydrogen",
            usage: {} as never,
            stopReason: "stop",
            timestamp: 2,
          },
          { role: "user", content: "edited turn-2", timestamp: 3 },
        ]),
        { sessionId: "pi-mid-fork-child" },
      )
      .result();
    assert.equal(childMsg.stopReason, "stop");
    assert.deepEqual(seenChildPrompts, [{ sessionId: "agy-mid-forked-1", text: "edited turn-2" }]);

    for (const h of handlers.get("session_shutdown") ?? []) {
      await h({ type: "session_shutdown" }, mockCtx);
    }
  } finally {
    fs.rmSync(agentsDir, { recursive: true, force: true });
    fs.rmSync(tmpSessionsDir, { recursive: true, force: true });
  }
});
