import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { isContextOverflow, isRetryableAssistantError } from "@earendil-works/pi-ai";
import {
  ACP_AUTH_REQUIRED_CODE,
  type AcpHttpMcpServer,
  AcpRequestStallError,
} from "../src/acp/client.ts";
import {
  HINDSIGHT_DISABLE_HOOKS_ENV,
  hasHostHindsightTools,
  resolveAgyChildEnv,
} from "../src/bridge/agent-files.ts";
import { AgyPiBridge } from "../src/bridge/server.ts";
import { BACKGROUND_ACP_TOOL_MESSAGE } from "../src/provider/prompt.ts";
import { type AgyAcpClientLike, AgyRuntime } from "../src/provider/runtime.ts";
import { AGY_STATE_ENTRY_TYPE, type AgyConversationState } from "../src/provider/state.ts";
import { createAntigravityStreamSimple, toPiUsage } from "../src/provider/stream.ts";
import { AgyReplayStore } from "../src/provider/turn.ts";
import { assertDeltasMatchPartial } from "./delta-replay.ts";
import { makeTranscript, testModel } from "./runtime-test-helpers.ts";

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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
        name: "pi-wave-r1",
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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

test("native wrapper tool replay store preserves output, explicit failures, and background tool status", async () => {
  const replayStore = new AgyReplayStore();
  const workingStatuses: Array<string | undefined> = [];
  let promptCalls = 0;
  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    onWorkingStatus: (msg) => workingStatuses.push(msg),
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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

    // Changing dynamic bridge tools rotates mcpServerName and resumes on the same warm client without respawning.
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
    assert.equal(spawnCount, 1);
    assert.deepEqual(calls, ["resume:1:sess-1-2", "prompt:1"]);
    assert.equal(aliveClient?.isAlive, true);
    assert.deepEqual(sessionMcpCalls, [
      {
        method: "newSession",
        mcpServers: [
          {
            type: "http",
            name: "pi-warmup-test-r1",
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
            name: "pi-warmup-test-r1",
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
            name: "pi-warmup-test-r2",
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

test("setup stall and abort during resumeSession dispose client without wiping stored conversationId", async () => {
  let disposeCount = 0;
  let newSessionCalls = 0;
  const resumedIds: string[] = [];
  let mode: "hang_init" | "hang_resume" | "ok" = "hang_init";

  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    firstResponseTimeoutMs: 40,
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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

test("streamSimple syncs prepareLoadout/codemode tools into main bridge and emits two text blocks for leading slash commands", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-loadout-"));
  const bridge = new AgyPiBridge("pi-loadout-test");
  bridge.setToolSource(() => [{ name: "read", description: "Static read", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  const seenToolsAtPrompt: Array<Array<{ name: string; description: string }>> = [];
  const seenPrompts: Array<Array<{ type: string; text?: string }>> = [];
  const seenSystemPromptAppends: Array<string | undefined> = [];
  const seenResumeMcp: Array<{ serverName?: string; systemPromptAppend?: string }> = [];
  let sessionSeq = 0;
  let spawnCount = 0;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-loadout",
    getToolMode: () => "pi",
    checkBinary: async () => ({ binary: "/bin/agy", version: "1.5.28" }),
    createClient() {
      spawnCount += 1;
      return {
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession(newOpts) {
          sessionSeq += 1;
          seenSystemPromptAppends.push(newOpts.systemPromptAppend);
          return { sessionId: `sess-${sessionSeq}` };
        },
        async resumeSession({ sessionId, mcpServers, systemPromptAppend }) {
          seenResumeMcp.push({ serverName: mcpServers?.[0]?.name, systemPromptAppend });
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
    assert.match(
      seenSystemPromptAppends[0] ?? "",
      /<project_context>remember this<\/project_context>/,
    );
    assert.deepEqual(seenPrompts[0], [{ type: "text", text: "/swarm audit repo" }]);
    assert.deepEqual(seenToolsAtPrompt[0], [
      {
        name: "pi__codemode",
        description: "Callable catalog: read, grep",
        inputSchema: {},
        _meta: { "antigravity/alwaysLoad": true },
      },
    ]);

    // Turn 2: prepareLoadout updates codemode catalog; rotates mcpServerName via warm resumeSession without respawn.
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
    assert.equal(spawnCount, 1);
    assert.equal(seenResumeMcp.length, 1);
    assert.equal(seenResumeMcp[0]?.serverName, "pi-loadout-test-r3");
    assert.match(seenResumeMcp[0]?.systemPromptAppend ?? "", /pi-loadout-test-r3/);
    assert.match(
      seenResumeMcp[0]?.systemPromptAppend ?? "",
      /<project_context>remember this<\/project_context>/,
    );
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

test("Turn 2+ forwards mid-conversation codemode section updates only in acp:pi mode without repeating Turn 1 system prompt", async () => {
  for (const mode of ["pi", "native"] as const) {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), `pi-agy-codemode-${mode}-`));
    const seenPrompts: Array<Array<{ type: string; text?: string }>> = [];
    const seenNewSessionSys: Array<string | undefined> = [];
    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      getToolMode: () => mode,
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession(newOpts) {
          seenNewSessionSys.push(newOpts.systemPromptAppend);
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
          model:
            "<model>\nYou are powered by the model Gemini 4 Hydrogen (id: gemini-4-hydrogen, provider: antigravity).\n</model>",
          codemode: "<codemode>\ninitial tools\n</codemode>",
        },
        timestamp: 0,
      };
      const user1 = { role: "user", content: "first", timestamp: 1 };
      const msg1 = await streamSimple(testModel(), makeTranscript([sysTurn1, user1])).result();
      assert.equal(msg1.stopReason, "stop");

      // Turn 2 without trailing system delta (or only Pi 1.9.1 built-in `model` delta after /model switch):
      // never repeat Turn 1 system prompt or forward built-in `model` section to agy.
      const sysModelDelta = {
        role: "system",
        content: "",
        sections: {
          model:
            "<model>\nYou are powered by the model Claude Opus 5.5 (id: claude-opus-5-5, provider: antigravity).\n</model>",
        },
        timestamp: 2,
      };
      const user2 = { role: "user", content: "second", timestamp: 2 };
      const msg2 = await streamSimple(
        testModel(),
        makeTranscript([sysTurn1, user1, msg1, sysModelDelta, user2]),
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
      const sys1 = seenNewSessionSys[0] ?? "";

      assert.match(sys1, /TURN1_CUSTOM_RULE/);
      assert.equal(sys1.includes("powered by the model"), false);
      assert.equal(p1, "first");
      assert.equal(p2, "second");
      assert.equal(p3.includes("TURN1_CUSTOM_RULE"), false);
      if (mode === "pi") {
        assert.match(sys1, /initial tools/);
        assert.match(p3, /Updated system prompt section "codemode":/);
        assert.match(p3, /connected: docs/);
        assert.match(p3, /Removed system prompt section "mcp_servers"\./);
      } else {
        assert.equal(sys1.includes("initial tools"), false);
        assert.equal(p3, "third");
      }
    } finally {
      await runtime.dispose();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }
});

test("warmupClient runs listSessions once per client, disposes on -32000 auth required, and respects abortWarmup", async () => {
  let listCalls = 0;
  let disposeCount = 0;
  let mode: "ok" | "auth_err" | "hang" = "ok";
  let hangAborted = false;

  const runtime = new AgyRuntime({
    cwd: "/work",
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: () => {
      let alive = true;
      return {
        get isAlive() {
          return alive;
        },
        async initialize() {
          return { protocolVersion: 1 };
        },
        async listSessions(opts) {
          listCalls += 1;
          if (mode === "auth_err") {
            throw Object.assign(new Error("Authentication required"), {
              code: ACP_AUTH_REQUIRED_CODE,
            });
          }
          if (mode === "hang") {
            return await new Promise((_resolve, reject) => {
              opts?.signal?.addEventListener(
                "abort",
                () => {
                  hangAborted = true;
                  const err = new Error("aborted");
                  err.name = "AbortError";
                  reject(err);
                },
                { once: true },
              );
            });
          }
          return { sessions: [] };
        },
        async newSession() {
          return { sessionId: "warm-1" };
        },
        async resumeSession(opts) {
          return { sessionId: opts.sessionId };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt() {
          return { stopReason: "end_turn" };
        },
        async dispose() {
          alive = false;
          disposeCount += 1;
        },
      };
    },
  });

  try {
    // 1. First warmup calls listSessions once; repeated warmup skips listSessions.
    await runtime.warmupClient();
    await runtime.warmupClient();
    assert.equal(listCalls, 1);
    assert.equal(runtime.isConnected, true);

    // Reset client via model/tool change simulation: dispose first, then test -32000 auth required disposal.
    await runtime.dispose();
    mode = "auth_err";
    const disposeBeforeAuth = disposeCount;
    await runtime.warmupClient();
    assert.equal(runtime.isConnected, false);
    assert.ok(disposeCount > disposeBeforeAuth);

    // 3. abortWarmup aborts an in-flight warmup client probe.
    mode = "hang";
    const warmupPromise = runtime.warmupClient();
    await new Promise((r) => setTimeout(r, 15));
    runtime.abortWarmup();
    await warmupPromise;
    assert.equal(hangAborted, true);
    assert.equal(runtime.isConnected, false);
  } finally {
    await runtime.dispose();
  }
});

test("streamSimple onConsumed clears activeTurn immediately on normal completion without spurious cancelSession", async () => {
  let cancelCalls = 0;
  let promptCalls = 0;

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
        return { sessionId: "consumed-sess-1" };
      },
      async resumeSession() {
        return { sessionId: "consumed-sess-1" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {
        cancelCalls += 1;
      },
      async prompt(_sid, _blocks, opts) {
        promptCalls += 1;
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: `reply-${promptCalls}` },
        });
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-consumed",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    const turnHandle = await runtime.startOrContinueTurn({
      modelId: "gemini-4-hydrogen",
      prompt: [{ type: "text", text: "first" }],
      messages: [{ role: "user", content: "first", timestamp: 1 }] as never,
      sessionId: "pi-consumed",
      branchEntries: [],
    });
    await turnHandle.controller.drainWave(() => {});
    turnHandle.onConsumed?.();

    const msg2 = await streamSimple(
      testModel(),
      makeTranscript([
        { role: "user", content: "first", timestamp: 1 },
        { role: "user", content: "second", timestamp: 2 },
      ]),
      { sessionId: "pi-consumed" },
    ).result();
    assert.equal(msg2.stopReason, "stop");
    assert.equal(cancelCalls, 0);
  } finally {
    await runtime.dispose();
  }
});

test("main MCP serverName rotation recycles client after maxMainMcpRotations and updates piToolsSystemPrompt", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-rot-cap-"));
  const bridge = new AgyPiBridge("pi-rot-cap");
  await bridge.start();

  let spawnCount = 0;
  let disposeCount = 0;
  const events: Array<{ spawn: number; method: string; serverName?: string; sys?: string }> = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-cap",
    getToolMode: () => "pi",
    maxMainMcpRotations: 2,
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: () => {
      const clientId = ++spawnCount;
      let alive = true;
      return {
        get isAlive() {
          return alive;
        },
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession(opts) {
          events.push({
            spawn: clientId,
            method: "newSession",
            serverName: opts.mcpServers?.[0]?.name,
            sys: opts.systemPromptAppend,
          });
          return { sessionId: "rot-sess-1" };
        },
        async resumeSession(opts) {
          events.push({
            spawn: clientId,
            method: "resumeSession",
            serverName: opts.mcpServers?.[0]?.name,
            sys: opts.systemPromptAppend,
          });
          return { sessionId: opts.sessionId };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: `ok-${clientId}` },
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

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-rot-cap",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    const t1 = await streamSimple(
      testModel(),
      makeTranscript([
        {
          role: "system",
          content: "",
          toolsAdded: [{ name: "t1", description: "T1", parameters: {} }],
          timestamp: 0,
        },
        { role: "user", content: "one", timestamp: 1 },
      ]),
      { sessionId: "pi-rot-cap" },
    ).result();
    assert.equal(t1.stopReason, "stop");
    assert.equal(spawnCount, 1);

    // Rotation #2 stays on warm client #1.
    const t2 = await streamSimple(
      testModel(),
      makeTranscript([
        {
          role: "system",
          content: "",
          toolsAdded: [{ name: "t2", description: "T2", parameters: {} }],
          timestamp: 0,
        },
        { role: "user", content: "one", timestamp: 1 },
        t1,
        { role: "user", content: "two", timestamp: 2 },
      ]),
      { sessionId: "pi-rot-cap" },
    ).result();
    assert.equal(t2.stopReason, "stop");
    assert.equal(spawnCount, 1);
    assert.equal(disposeCount, 0);

    // Rotation #3 exceeds maxMainMcpRotations=2 -> recycles client #1 and resumes on client #2 with -r3.
    const t3 = await streamSimple(
      testModel(),
      makeTranscript([
        {
          role: "system",
          content: "",
          toolsAdded: [{ name: "t3", description: "T3", parameters: {} }],
          timestamp: 0,
        },
        { role: "user", content: "one", timestamp: 1 },
        t1,
        { role: "user", content: "two", timestamp: 2 },
        t2,
        { role: "user", content: "three", timestamp: 3 },
      ]),
      { sessionId: "pi-rot-cap" },
    ).result();
    assert.equal(t3.stopReason, "stop");
    assert.equal(spawnCount, 2);
    assert.equal(disposeCount, 1);
    assert.deepEqual(
      events.map((e) => ({ spawn: e.spawn, method: e.method, serverName: e.serverName })),
      [
        { spawn: 1, method: "newSession", serverName: "pi-rot-cap-r1" },
        { spawn: 1, method: "resumeSession", serverName: "pi-rot-cap-r2" },
        { spawn: 2, method: "resumeSession", serverName: "pi-rot-cap-r3" },
      ],
    );
    assert.match(events[1]?.sys ?? "", /MCP server pi-rot-cap-r2/);
    assert.match(events[2]?.sys ?? "", /MCP server pi-rot-cap-r3/);
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("runtime syncs config_option_update without disarming watchdog and re-applies desired model on next turn", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-config-update-"));
  const setConfigCalls: Array<{ configId: string; value: string }> = [];
  let turnNumber = 0;

  const runtime = new AgyRuntime({
    cwd: process.cwd(),
    agentsDir,
    getToolMode: () => "native",
    firstResponseTimeoutMs: 40,
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return {
          sessionId: "cfg-sess-1",
          configOptions: [
            {
              id: "model",
              category: "model",
              type: "select",
              currentValue: "gemini-4-hydrogen",
              options: [
                { value: "gemini-4-hydrogen", name: "Gemini 4 Hydrogen" },
                { value: "gemini-4-carbon", name: "Gemini 4 Carbon" },
              ],
            },
          ],
        };
      },
      async resumeSession() {
        return { sessionId: "cfg-sess-1" };
      },
      async setConfigOption(_sid, configId, value) {
        setConfigCalls.push({ configId, value });
        return {
          configOptions: [
            {
              id: "model",
              category: "model",
              type: "select",
              currentValue: value,
              options: [
                { value: "gemini-4-hydrogen", name: "Gemini 4 Hydrogen" },
                { value: "gemini-4-carbon", name: "Gemini 4 Carbon" },
              ],
            },
          ],
        };
      },
      cancelSession() {},
      async prompt(_sid, _blocks, opts) {
        turnNumber += 1;
        opts?.onUpdate?.({
          sessionUpdate: "config_option_update",
          configOptions: [
            {
              id: "model",
              category: "model",
              type: "select",
              currentValue: "gemini-4-carbon",
              options: [
                { value: "gemini-4-hydrogen", name: "Gemini 4 Hydrogen" },
                { value: "gemini-4-carbon", name: "Gemini 4 Carbon" },
              ],
            },
          ],
        });
        if (turnNumber === 1) {
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "turn1" },
          });
          return { stopReason: "end_turn" };
        }
        // Turn 2 emits no text/thought/tool after config_option_update -> watchdog must still fire!
        await new Promise((r) => setTimeout(r, 120));
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-cfg-update",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    const t1 = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "hi", timestamp: 1 }]),
      { sessionId: "pi-cfg-update" },
    ).result();
    assert.equal(t1.stopReason, "stop");
    assert.deepEqual(setConfigCalls, []);

    // Turn 2 should detect cached model drifted to gemini-4-carbon and call setConfigOption back to gemini-4-hydrogen.
    const t2 = await streamSimple(
      testModel(),
      makeTranscript([
        { role: "user", content: "hi", timestamp: 1 },
        t1,
        { role: "user", content: "next", timestamp: 2 },
      ]),
      { sessionId: "pi-cfg-update" },
    ).result();
    assert.equal(t2.stopReason, "error");
    assert.match(t2.errorMessage ?? "", /no initial ACP response/);
    assert.deepEqual(setConfigCalls, [{ configId: "model", value: "gemini-4-hydrogen" }]);
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("AgyRuntime suppresses native tool replay when wrapper tool is inactive while keeping working status", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-nowrapper-"));
  const workingStatuses: Array<string | undefined> = [];
  const replayStore = new AgyReplayStore();

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    getToolMode: () => "pi",
    isWrapperToolActive: () => false,
    onWorkingStatus: (msg) => workingStatuses.push(msg),
    checkBinary: async () => ({ binary: "/bin/agy", version: "1.5.29" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "no-wrapper-sess" };
      },
      async resumeSession() {
        return { sessionId: "no-wrapper-sess" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {},
      async prompt(_sid, _blocks, opts) {
        // 1. Native completed tool
        opts?.onUpdate?.({
          sessionUpdate: "tool_call",
          toolCallId: "native-ok",
          title: "hindsight search",
          kind: "search",
          status: "in_progress",
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call_update",
          toolCallId: "native-ok",
          status: "completed",
          rawOutput: { content: [{ type: "text", text: "memory hit" }] },
        });
        // 2. Native failed tool
        opts?.onUpdate?.({
          sessionUpdate: "tool_call",
          toolCallId: "native-err",
          title: "hindsight read",
          status: "in_progress",
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call_update",
          toolCallId: "native-err",
          status: "failed",
          rawOutput: { content: [{ type: "text", text: "missing page" }] },
        });
        // 3. Background in-progress native tool flushed when text arrives
        opts?.onUpdate?.({
          sessionUpdate: "tool_call",
          toolCallId: "native-bg",
          title: "background task",
          status: "in_progress",
        });
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "answered without wrapper" },
        });
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-nowrapper",
    getBranchEntries: () => [],
    replayStore,
  });

  try {
    const result = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "hi", timestamp: 1 }]),
      { sessionId: "pi-nowrapper" },
    ).result();

    assert.equal(result.stopReason, "stop");
    assert.deepEqual(
      result.content.filter((b) => b.type === "toolCall"),
      [],
    );
    assert.deepEqual(
      result.content.filter((b) => b.type === "text").map((b) => b.text),
      ["answered without wrapper"],
    );
    assert.ok(
      workingStatuses.some(
        (s) => s?.includes("hindsight search") || s?.includes("background task"),
      ),
    );
    replayStore.clear();
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("AgyRuntime emits only bridged toolCall when wrapper tool is inactive", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-nowrapper-bridge-"));
  const bridge = new AgyPiBridge("pi-nowrapper-test");
  bridge.setToolSource(() => [{ name: "read", description: "Read", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();
  let releasePrompt: (() => void) | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-nw",
    getToolMode: () => "pi",
    isWrapperToolActive: () => false,
    checkBinary: async () => ({ binary: "/bin/agy", version: "1.5.29" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        return { sessionId: "nw-bridge-sess" };
      },
      async resumeSession() {
        return { sessionId: "nw-bridge-sess" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {
        releasePrompt?.();
      },
      async prompt(_sid, _blocks, opts) {
        // Native tool completes first
        opts?.onUpdate?.({
          sessionUpdate: "tool_call",
          toolCallId: "native-1",
          title: "call_mcp_tool(hindsight)",
          status: "in_progress",
        });
        opts?.onUpdate?.({
          sessionUpdate: "tool_call_update",
          toolCallId: "native-1",
          status: "completed",
          rawOutput: { content: [{ type: "text", text: "ok" }] },
        });
        // Then bridged tool call
        opts?.onUpdate?.({
          sessionUpdate: "tool_call",
          toolCallId: "tc-bridged-1",
          name: "pi__read",
          title: "pi__read",
          status: "in_progress",
        });
        void fetch(bridge.url!, {
          method: "POST",
          headers: { "content-type": "application/json", "x-pi-bridge-token": "tok-nw" },
          body: JSON.stringify({
            jsonrpc: "2.0",
            id: 1,
            method: "tools/call",
            params: { name: "pi__read", arguments: { path: "README.md" } },
          }),
        }).catch(() => {});
        await new Promise<void>((resolve) => {
          releasePrompt = resolve;
        });
        return { stopReason: "cancelled" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-nw-bridge",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    const wave = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "read", timestamp: 1 }]),
      { sessionId: "pi-nw-bridge" },
    ).result();
    assert.equal(wave.stopReason, "toolUse");
    const calls = wave.content.filter((b) => b.type === "toolCall");
    assert.equal(calls.length, 1);
    assert.equal(calls[0]?.name, "read");
  } finally {
    releasePrompt?.();
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});
