import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type { Api, Model } from "@earendil-works/pi-ai";
import { AgyPiBridge } from "../src/bridge/server.ts";
import { AgyRuntime } from "../src/provider/runtime.ts";
import { AGY_STATE_ENTRY_TYPE, type AgyConversationState } from "../src/provider/state.ts";
import { createAntigravityStreamSimple } from "../src/provider/stream.ts";
import { AgyReplayStore } from "../src/provider/turn.ts";
import { assertDeltasMatchPartial } from "./delta-replay.ts";
import { makeTranscript, testModel } from "./runtime-test-helpers.ts";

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
  const seenSystemPromptAppends: Array<string | undefined> = [];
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    onPersistedState: (s) => persistedStates.push(s),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession(newOpts) {
        seenSystemPromptAppends.push(newOpts.systemPromptAppend);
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
    assert.match(seenSystemPromptAppends[0] ?? "", /CUSTOM_SYS_NOTE/);
    assert.equal(seenPrompts[0]?.text.includes("CUSTOM_SYS_NOTE"), false);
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
      checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
  const seenSystemPromptAppends: Array<string | undefined> = [];
  let mcpToolContent: Array<{ type: string; text?: string }> | undefined;
  let releasePrompt1: (() => void) | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-img",
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession(newOpts) {
        seenSystemPromptAppends.push(newOpts.systemPromptAppend);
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
    assert.match(seenSystemPromptAppends[0] ?? "", /CUSTOM_SYS_ONCE/);
    assert.equal((seenPrompts[0]?.blocks[0]?.text ?? "").includes("CUSTOM_SYS_ONCE"), false);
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
  const seenSystemPromptAppends: Array<string | undefined> = [];
  let newSessionCalls = 0;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-fallback",
    getToolMode: () => "pi",
    cancelGraceMs: 10,
    ensureBridge: async () => true,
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
        async newSession(newOpts) {
          newSessionCalls += 1;
          seenSystemPromptAppends.push(newOpts.systemPromptAppend);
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
    assert.match(seenSystemPromptAppends[1] ?? "", /PROJECT_RULES_KEEP/);
    const fallbackText = seenPrompts[1]?.blocks[0]?.text ?? "";
    assert.equal(fallbackText.includes("PROJECT_RULES_KEEP"), false);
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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

test("Issue #1: orphaned bridged tool disconnect aborts stalled prompt, rejects racing calls, and continues on same sessionId (with or without steer) while queued disconnect never aborts", async () => {
  // 1a. Active executing bridged call disconnects over HTTP -> racing call-2 is rejected ->
  // Pi finishes call-1 -> runtime delivers buildOrphanedToolContinuationPrompt on same ACP sessionId.
  {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-orphan-1a-"));
    const bridge = new AgyPiBridge("pi-orphan-1a");
    bridge.setToolSource(() => [
      { name: "bash", description: "run bash", parameters: {} },
      { name: "edit", description: "edit file", parameters: {} },
    ]);
    bridge.refreshTools();
    await bridge.start();

    const token = "tok-orphan-1a";
    const branchEntries: Array<{
      type: string;
      id: string;
      parentId?: string | null;
      customType?: string;
      data?: unknown;
      message?: Record<string, unknown>;
    }> = [];
    const seenPrompts: Array<{ sessionId: string; text: string }> = [];
    let newSessionCount = 0;
    let cancelCount = 0;
    let stSeq = 0;
    let req1: http.ClientRequest | undefined;
    let releasePrompt1: (() => void) | undefined;
    let prompt1Settled = false;

    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      bridge,
      bridgeToken: token,
      getToolMode: () => "pi",
      cancelGraceMs: 500,
      bridgedToolAckTimeoutMs: 500,
      ensureBridge: async () => true,
      checkBinary: async () => ({ binary: "agy", version: "1.5.29" }),
      onPersistedState: (s) => {
        branchEntries.push({
          type: "custom",
          id: `st-${++stSeq}`,
          customType: AGY_STATE_ENTRY_TYPE,
          data: s,
        });
      },
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          newSessionCount += 1;
          return { sessionId: "sess-orphan-1" };
        },
        async resumeSession() {
          return { sessionId: "sess-orphan-1" };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {
          cancelCount += 1;
        },
        async prompt(sid, blocks, opts) {
          seenPrompts.push({
            sessionId: sid,
            text: blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n"),
          });
          if (seenPrompts.length === 1) {
            opts?.signal?.addEventListener(
              "abort",
              () => {
                cancelCount += 1;
              },
              { once: true },
            );
            const parsed = new URL(bridge.url!);
            req1 = http.request(
              {
                hostname: parsed.hostname,
                port: Number(parsed.port),
                path: parsed.pathname,
                method: "POST",
                headers: {
                  "content-type": "application/json",
                  "x-pi-bridge-token": token,
                },
              },
              () => {},
            );
            req1.on("error", () => {});
            req1.write(
              JSON.stringify({
                jsonrpc: "2.0",
                id: 1,
                method: "tools/call",
                params: { name: "pi__bash", arguments: { command: "long-cmd" } },
              }),
            );
            req1.end();

            await new Promise<void>((resolve) => {
              releasePrompt1 = resolve;
            });
            prompt1Settled = true;
            return { stopReason: "cancelled" };
          }

          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "recovered cleanly" },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-orphan-1a",
      getBranchEntries: () => branchEntries,
      replayStore: new AgyReplayStore(),
    });

    try {
      const u1 = { role: "user", content: "run long command", timestamp: 1 };
      branchEntries.push({ type: "message", id: "u1", message: u1 });
      const msg1 = await streamSimple(testModel(), makeTranscript([u1])).result();
      assert.equal(msg1.stopReason, "toolUse");
      const bashCall = msg1.content.find((b) => b.type === "toolCall");
      assert.ok(bashCall && bashCall.type === "toolCall");
      branchEntries.push({ type: "message", id: "a1", message: msg1 as never });

      while (!bridge.pendingCallIds.includes(bashCall.id)) {
        await new Promise((r) => setTimeout(r, 5));
      }

      // Simulate agy's 180s MCP client HTTP timeout/disconnect while Pi is executing bashCall.
      req1!.destroy();
      while (cancelCount < 1) {
        await new Promise((r) => setTimeout(r, 5));
      }

      // Racing call-2 arriving while orphaned turn is waiting must be rejected cleanly without reaching Pi.
      const racingRes = await fetch(bridge.url!, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-pi-bridge-token": token,
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 2,
          method: "tools/call",
          params: { name: "pi__edit", arguments: { path: "x.txt" } },
        }),
      });
      const racingJson = (await racingRes.json()) as {
        result: { content: Array<{ text: string }>; isError: boolean };
      };
      assert.equal(racingJson.result.isError, true);
      assert.equal(
        racingJson.result.content[0]?.text,
        "antigravity: previous tool call is still executing in pi; waiting for it to finish before continuing.",
      );
      assert.deepEqual(bridge.pendingCallIds, []);

      // Allow Prompt 1 to finish unwinding.
      releasePrompt1?.();
      while (!prompt1Settled) {
        await new Promise((r) => setTimeout(r, 5));
      }

      // Now Pi finishes executing bashCall and resumes turn 2.
      const tr1 = {
        role: "toolResult",
        toolCallId: bashCall.id,
        toolName: "bash",
        content: [{ type: "text", text: "build finished ok" }],
        isError: false,
        timestamp: 2,
      };
      branchEntries.push({ type: "message", id: "tr1", message: tr1 });

      const msg2 = await streamSimple(testModel(), makeTranscript([u1, msg1, tr1])).result();
      assert.equal(msg2.stopReason, "stop");
      assert.deepEqual(msg2.content, [{ type: "text", text: "recovered cleanly" }]);
      assert.equal(newSessionCount, 1);
      assert.equal(seenPrompts.length, 2);
      assert.equal(seenPrompts[1]?.sessionId, "sess-orphan-1");
      assert.match(seenPrompts[1]?.text ?? "", /disconnected or timed out/);
      assert.match(seenPrompts[1]?.text ?? "", /build finished ok/);
      await runtime.settleAfterAgentEnd();
    } finally {
      await runtime.dispose();
      await bridge.close();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }

  // 1b. Orphaned disconnect combined with a concurrent user steer includes BOTH orphaned result and user steer.
  {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-orphan-1b-"));
    const bridge = new AgyPiBridge("pi-orphan-1b");
    bridge.setToolSource(() => [{ name: "bash", description: "run bash", parameters: {} }]);
    bridge.refreshTools();
    await bridge.start();

    const token = "tok-orphan-1b";
    const seenPrompts: Array<{ sessionId: string; text: string }> = [];
    let newSessionCount = 0;
    let cancelCount = 0;
    let req1: http.ClientRequest | undefined;
    let releasePrompt1: (() => void) | undefined;

    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      bridge,
      bridgeToken: token,
      getToolMode: () => "pi",
      cancelGraceMs: 500,
      ensureBridge: async () => true,
      checkBinary: async () => ({ binary: "agy", version: "1.5.29" }),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          newSessionCount += 1;
          return { sessionId: "sess-orphan-steer" };
        },
        async resumeSession() {
          return { sessionId: "sess-orphan-steer" };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {
          cancelCount += 1;
          releasePrompt1?.();
        },
        async prompt(sid, blocks, opts) {
          seenPrompts.push({
            sessionId: sid,
            text: blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n"),
          });
          if (seenPrompts.length === 1) {
            opts?.signal?.addEventListener(
              "abort",
              () => {
                cancelCount += 1;
                releasePrompt1?.();
              },
              { once: true },
            );
            const parsed = new URL(bridge.url!);
            req1 = http.request(
              {
                hostname: parsed.hostname,
                port: Number(parsed.port),
                path: parsed.pathname,
                method: "POST",
                headers: {
                  "content-type": "application/json",
                  "x-pi-bridge-token": token,
                },
              },
              () => {},
            );
            req1.on("error", () => {});
            req1.write(
              JSON.stringify({
                jsonrpc: "2.0",
                id: 1,
                method: "tools/call",
                params: { name: "pi__bash", arguments: { command: "test-cmd" } },
              }),
            );
            req1.end();
            await new Promise<void>((resolve) => {
              releasePrompt1 = resolve;
            });
            return { stopReason: "cancelled" };
          }
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "steered orphan handled" },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-orphan-1b",
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });

    try {
      const u1 = { role: "user", content: "run check", timestamp: 1 };
      const msg1 = await streamSimple(testModel(), makeTranscript([u1])).result();
      const bashCall = msg1.content.find((b) => b.type === "toolCall");
      assert.ok(bashCall && bashCall.type === "toolCall");

      while (!bridge.pendingCallIds.includes(bashCall.id)) {
        await new Promise((r) => setTimeout(r, 5));
      }
      req1!.destroy();
      while (cancelCount < 1) {
        await new Promise((r) => setTimeout(r, 5));
      }

      const msg2 = await streamSimple(
        testModel(),
        makeTranscript([
          u1,
          msg1,
          {
            role: "toolResult",
            toolCallId: bashCall.id,
            toolName: "bash",
            content: [{ type: "text", text: "stderr line 42" }],
            isError: false,
            timestamp: 2,
          },
          { role: "user", content: "also check stderr", timestamp: 3 },
        ]),
      ).result();
      assert.equal(msg2.stopReason, "stop");
      assert.equal(newSessionCount, 1);
      assert.equal(seenPrompts.length, 2);
      assert.equal(seenPrompts[1]?.sessionId, "sess-orphan-steer");
      assert.match(seenPrompts[1]?.text ?? "", /stderr line 42/);
      assert.match(seenPrompts[1]?.text ?? "", /also check stderr$/);
      await runtime.settleAfterAgentEnd();
    } finally {
      await runtime.dispose();
      await bridge.close();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }

  // 1c. Queued-but-undrained bridge call disconnects cleanly without aborting the turn.
  {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-orphan-1c-"));
    const bridge = new AgyPiBridge("pi-orphan-1c");
    bridge.setToolSource(() => [
      { name: "bash", description: "run bash", parameters: {} },
      { name: "edit", description: "edit file", parameters: {} },
    ]);
    bridge.refreshTools();
    await bridge.start();

    const token = "tok-orphan-1c";
    let cancelCount = 0;
    let allowCall2: (() => void) | undefined;
    const call2Gate = new Promise<void>((resolve) => {
      allowCall2 = resolve;
    });
    let req2: http.ClientRequest | undefined;

    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      bridge,
      bridgeToken: token,
      getToolMode: () => "pi",
      bridgedToolAckTimeoutMs: 500,
      ensureBridge: async () => true,
      checkBinary: async () => ({ binary: "agy", version: "1.5.29" }),
      createClient: () => ({
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          return { sessionId: "sess-orphan-queue" };
        },
        async resumeSession() {
          return { sessionId: "sess-orphan-queue" };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {
          cancelCount += 1;
        },
        async prompt(_sid, _blocks, opts) {
          opts?.onUpdate?.({
            sessionUpdate: "tool_call",
            toolCallId: "tc-bash-1",
            name: "pi__bash",
            title: "pi__bash",
            status: "in_progress",
          });
          const call1Promise = fetch(bridge.url!, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              "x-pi-bridge-token": token,
            },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 1,
              method: "tools/call",
              params: { name: "pi__bash", arguments: { command: "echo ok" } },
            }),
          });

          await call2Gate;

          // Call 2 arrives after Wave 1 drained call 1, so it sits queued until drained or cancelled.
          const parsed = new URL(bridge.url!);
          req2 = http.request(
            {
              hostname: parsed.hostname,
              port: Number(parsed.port),
              path: parsed.pathname,
              method: "POST",
              headers: {
                "content-type": "application/json",
                "x-pi-bridge-token": token,
              },
            },
            () => {},
          );
          req2.on("error", () => {});
          req2.write(
            JSON.stringify({
              jsonrpc: "2.0",
              id: 2,
              method: "tools/call",
              params: { name: "pi__edit", arguments: { path: "unused.txt" } },
            }),
          );
          req2.end();

          const res1 = await call1Promise;
          assert.equal(res1.status, 200);
          opts?.onUpdate?.({
            sessionUpdate: "tool_call_update",
            toolCallId: "tc-bash-1",
            status: "completed",
          });
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "all done" },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {},
      }),
    });

    const streamSimple = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-orphan-1c",
      getBranchEntries: () => [],
      replayStore: new AgyReplayStore(),
    });

    try {
      const u1 = { role: "user", content: "run bash", timestamp: 1 };
      const msg1 = await streamSimple(testModel(), makeTranscript([u1])).result();
      assert.equal(msg1.stopReason, "toolUse");
      const bashCall = msg1.content.find((b) => b.type === "toolCall");
      assert.ok(bashCall && bashCall.type === "toolCall");

      // Release call-2 while Wave 1 is over and before Wave 2 drains.
      allowCall2?.();
      while (bridge.pendingCallIds.length < 2) {
        await new Promise((r) => setTimeout(r, 5));
      }

      // Destroy queued call-2 socket; runtime must purge it from queue without cancelling the turn.
      req2!.destroy();
      while (bridge.pendingCallIds.length > 1) {
        await new Promise((r) => setTimeout(r, 5));
      }
      await new Promise((r) => setTimeout(r, 20));
      assert.equal(cancelCount, 0);

      const msg2 = await streamSimple(
        testModel(),
        makeTranscript([
          u1,
          msg1,
          {
            role: "toolResult",
            toolCallId: bashCall.id,
            toolName: "bash",
            content: [{ type: "text", text: "ok" }],
            isError: false,
            timestamp: 2,
          },
        ]),
      ).result();
      assert.equal(msg2.stopReason, "stop");
      assert.deepEqual(msg2.content, [{ type: "text", text: "all done" }]);
      assert.equal(cancelCount, 0);
      await runtime.settleAfterAgentEnd();
    } finally {
      await runtime.dispose();
      await bridge.close();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }
});

test("Issue #2: pre-first-response abort writes empty antigravity aborted entry without invalidating active ACP session", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-abort-reuse-"));
  const branchEntries: Array<{
    type: string;
    id: string;
    parentId?: string | null;
    customType?: string;
    data?: unknown;
    message?: Record<string, unknown>;
  }> = [];
  const seenPrompts: Array<{ sessionId: string; text: string }> = [];
  let newSessionCount = 0;
  let closeSessionCount = 0;
  let stSeq = 0;
  let releaseAbortedPrompt: (() => void) | undefined;

  const pendingStates: unknown[] = [];
  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    getToolMode: () => "native",
    cancelGraceMs: 500,
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.29" }),
    onPersistedState: (s) => {
      pendingStates.push(s);
    },
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        newSessionCount += 1;
        return { sessionId: "sess-keep-1" };
      },
      async resumeSession() {
        return { sessionId: "sess-keep-1" };
      },
      async closeSession() {
        closeSessionCount += 1;
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {
        releaseAbortedPrompt?.();
      },
      async prompt(sid, blocks, opts) {
        const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
        seenPrompts.push({ sessionId: sid, text });
        if (seenPrompts.length === 1) {
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "first turn done" },
          });
          return { stopReason: "end_turn" };
        }
        if (seenPrompts.length === 2) {
          // Wait before emitting ANY response chunk so Turn 2 aborts pre-first-response.
          await new Promise<void>((resolve) => {
            releaseAbortedPrompt = resolve;
            opts?.signal?.addEventListener("abort", () => resolve(), { once: true });
          });
          return { stopReason: "cancelled" };
        }
        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "continued on same session" },
        });
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-abort-reuse",
    getBranchEntries: () => branchEntries,
    replayStore: new AgyReplayStore(),
  });

  try {
    const u1 = { role: "user", content: "hello turn 1", timestamp: 1 };
    branchEntries.push({ type: "message", id: "u1", message: u1 });
    const msg1 = await streamSimple(testModel(), makeTranscript([u1])).result();
    assert.equal(msg1.stopReason, "stop");
    branchEntries.push({ type: "message", id: "a1", message: msg1 as never });
    for (const s of pendingStates.splice(0)) {
      branchEntries.push({
        type: "custom",
        id: `st-${++stSeq}`,
        customType: AGY_STATE_ENTRY_TYPE,
        data: s,
      });
    }
    assert.equal(stSeq, 1);

    // Turn 2 aborts before first response.
    const u2 = { role: "user", content: "aborted turn 2", timestamp: 2 };
    branchEntries.push({ type: "message", id: "u2", message: u2 });
    const ac = new AbortController();
    const wave2 = streamSimple(testModel(), makeTranscript([u1, msg1, u2]), { signal: ac.signal });
    while (seenPrompts.length < 2) {
      await new Promise((r) => setTimeout(r, 5));
    }
    ac.abort();
    const msg2 = await wave2.result();
    assert.equal(msg2.stopReason, "aborted");
    assert.deepEqual(msg2.content, []);
    // Pre-first-response abort must NOT emit an antigravity-state entry.
    assert.equal(pendingStates.length, 0);
    assert.equal(stSeq, 1);
    branchEntries.push({ type: "message", id: "a2-abort", message: msg2 as never });

    // Turn 3 must continue on the same ACP session without re-seeding <conversation_history>.
    const u3 = { role: "user", content: "continue from turn 1", timestamp: 3 };
    branchEntries.push({ type: "message", id: "u3", message: u3 });
    const msg3 = await streamSimple(testModel(), makeTranscript([u1, msg1, u2, msg2, u3])).result();
    assert.equal(msg3.stopReason, "stop");
    assert.deepEqual(msg3.content, [{ type: "text", text: "continued on same session" }]);
    assert.equal(newSessionCount, 1);
    assert.equal(closeSessionCount, 0);
    assert.equal(seenPrompts[2]?.sessionId, "sess-keep-1");
    assert.equal(seenPrompts[2]?.text, "continue from turn 1");
    await runtime.settleAfterAgentEnd();
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("Issue #3: mid-turn steer racing serial bridged tool call during interrupt flush/ack window returns interrupt rejection", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-steer-race-"));
  const bridge = new AgyPiBridge("pi-steer-race");
  bridge.setToolSource(() => [
    { name: "bash", description: "run bash", parameters: {} },
    { name: "edit", description: "edit file", parameters: {} },
  ]);
  bridge.refreshTools();
  await bridge.start();

  const token = "tok-steer-race";
  const seenPrompts: Array<{ sessionId: string; text: string }> = [];
  let newSessionCount = 0;
  let call2ErrorText: string | undefined;
  let releasePrompt1: (() => void) | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: token,
    getToolMode: () => "pi",
    bridgedToolAckTimeoutMs: 500,
    cancelGraceMs: 500,
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.29" }),
    createClient: () => ({
      isAlive: true,
      async initialize() {
        return { protocolVersion: 1 };
      },
      async newSession() {
        newSessionCount += 1;
        return { sessionId: "sess-steer-race" };
      },
      async resumeSession() {
        return { sessionId: "sess-steer-race" };
      },
      async setConfigOption() {
        return {};
      },
      cancelSession() {
        releasePrompt1?.();
      },
      async prompt(sid, blocks, opts) {
        seenPrompts.push({
          sessionId: sid,
          text: blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n"),
        });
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
            toolCallId: "tc-bash-1",
            name: "pi__bash",
            title: "pi__bash",
            status: "in_progress",
          });
          const res1 = await fetch(bridge.url!, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              "x-pi-bridge-token": token,
            },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 1,
              method: "tools/call",
              params: { name: "pi__bash", arguments: { command: "echo step1" } },
            }),
          });
          assert.equal(res1.status, 200);

          // #interruptActiveTurn is now awaiting waitForBridgedToolsAck BEFORE ACP ack arrives;
          // simulate model immediately firing a serial tool call (call-2) before noticing cancellation.
          const res2 = await fetch(bridge.url!, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              "x-pi-bridge-token": token,
            },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 2,
              method: "tools/call",
              params: { name: "pi__edit", arguments: { path: "a.txt" } },
            }),
          });
          const json2 = (await res2.json()) as {
            result: { content: Array<{ text: string }>; isError: boolean };
          };
          assert.equal(json2.result.isError, true);
          call2ErrorText = json2.result.content[0]?.text;

          // Now emit the delayed ACP ack so waitForBridgedToolsAck finishes cleanly.
          opts?.onUpdate?.({
            sessionUpdate: "tool_call_update",
            toolCallId: "tc-bash-1",
            status: "completed",
          });

          await new Promise<void>((resolve) => {
            releasePrompt1 = resolve;
          });
          return { stopReason: "cancelled" };
        }

        opts?.onUpdate?.({
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "summarized after steer" },
        });
        return { stopReason: "end_turn" };
      },
      async dispose() {},
    }),
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-steer-race",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
    const u1 = { role: "user", content: "run bash then edit", timestamp: 1 };
    const msg1 = await streamSimple(testModel(), makeTranscript([u1])).result();
    assert.equal(msg1.stopReason, "toolUse");
    const bashCall = msg1.content.find((b) => b.type === "toolCall");
    assert.ok(bashCall && bashCall.type === "toolCall");

    const msg2 = await streamSimple(
      testModel(),
      makeTranscript([
        u1,
        msg1,
        {
          role: "toolResult",
          toolCallId: bashCall.id,
          toolName: "bash",
          content: [{ type: "text", text: "bash done" }],
          isError: false,
          timestamp: 2,
        },
        { role: "user", content: "stop and summarize", timestamp: 3 },
      ]),
    ).result();
    assert.equal(msg2.stopReason, "stop");
    assert.deepEqual(msg2.content, [{ type: "text", text: "summarized after steer" }]);
    assert.equal(call2ErrorText, "antigravity: turn interrupted before tool call ran.");
    assert.equal(newSessionCount, 1);
    assert.equal(seenPrompts.length, 2);
    assert.equal(seenPrompts[1]?.sessionId, "sess-steer-race");
    assert.equal(seenPrompts[1]?.text, "stop and summarize");
    await runtime.settleAfterAgentEnd();
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});
