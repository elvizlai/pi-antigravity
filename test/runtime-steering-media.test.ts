import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type { Api, Model } from "@earendil-works/pi-ai";
import type { AgyPiBridge, BridgeToolDef } from "../src/bridge/server.ts";
import { AgyRuntime } from "../src/provider/runtime.ts";
import { AGY_STATE_ENTRY_TYPE, type AgyConversationState } from "../src/provider/state.ts";
import { createAntigravityStreamSimple } from "../src/provider/stream.ts";
import { AgyReplayStore } from "../src/provider/turn.ts";
import { assertDeltasMatchPartial } from "./delta-replay.ts";
import {
  callBridgeTool,
  createMockAcpClient,
  makeTranscript,
  startTestBridge,
  stubCheckBinary,
  testModel,
} from "./runtime-test-helpers.ts";

type BridgeToolResponse = {
  result: { isError?: boolean; content: Array<{ type: string; text?: string }> };
};

type SimpleToolDef = BridgeToolDef;

const READ_TOOL: SimpleToolDef = { name: "read", description: "read file", parameters: {} };
const BASH_TOOL: SimpleToolDef = { name: "bash", description: "run bash", parameters: {} };
const EDIT_TOOL: SimpleToolDef = { name: "edit", description: "edit file", parameters: {} };

function toolRes(toolCallId: string, toolName: string, text: string, timestamp: number) {
  return {
    role: "toolResult" as const,
    toolCallId,
    toolName,
    content: [{ type: "text" as const, text }],
    isError: false,
    timestamp,
  };
}

function imgRes(
  toolCallId: string,
  data: string,
  mimeType: string,
  timestamp: number,
  labelMime = mimeType,
) {
  return {
    role: "toolResult" as const,
    toolCallId,
    toolName: "read",
    content: [
      { type: "text" as const, text: `Read image file [${labelMime}]` },
      { type: "image" as const, data, mimeType },
    ],
    isError: false,
    timestamp,
  };
}

function openDisconnectableBridgeCall(
  bridge: AgyPiBridge,
  token: string,
  id: number,
  name: string,
  args: Record<string, unknown>,
): http.ClientRequest {
  const parsed = new URL(bridge.url!);
  const req = http.request(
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
  req.on("error", () => {});
  req.write(
    JSON.stringify({
      jsonrpc: "2.0",
      id,
      method: "tools/call",
      params: { name, arguments: args },
    }),
  );
  req.end();
  return req;
}

type RuntimeOptions = ConstructorParameters<typeof AgyRuntime>[0];
type MockAcpClient = ReturnType<NonNullable<RuntimeOptions["createClient"]>>;

async function withPiBridgeRuntime(
  opts: {
    name: string;
    token: string;
    sessionId: string;
    tools: SimpleToolDef[];
    createClient: (bridge: AgyPiBridge) => MockAcpClient;
    runtimeOptions?: Partial<RuntimeOptions>;
    getBranchEntries?: () => never;
    getAllEntries?: () => never;
  },
  fn: (ctx: {
    bridge: AgyPiBridge;
    runtime: AgyRuntime;
    streamSimple: ReturnType<typeof createAntigravityStreamSimple>;
    token: string;
  }) => Promise<void>,
): Promise<void> {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), `pi-agy-${opts.name}-`));
  const bridge = await startTestBridge(`pi-${opts.name}`, opts.tools, opts.token);
  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: opts.token,
    toolMode: "pi",
    ensureBridge: async () => true,
    checkBinary: stubCheckBinary,
    createClient: () => opts.createClient(bridge),
    ...opts.runtimeOptions,
  });
  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => opts.sessionId,
    getBranchEntries: opts.getBranchEntries ?? (() => []),
    ...(opts.getAllEntries ? { getAllEntries: opts.getAllEntries } : {}),
    replayStore: new AgyReplayStore(),
  });
  try {
    await fn({ bridge, runtime, streamSimple, token: opts.token });
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
}

test("mid-turn steering in acp:pi flushes executed tool results, cancels superseded prompt, and sends steered prompt", async () => {
  const events: string[] = [];
  const seenPrompts: Array<{ sessionId: string; text: string }> = [];
  const seenSystemPromptAppends: Array<string | undefined> = [];
  const persistedStates: AgyConversationState[] = [];
  let activePromptCalls = 0;
  let maxConcurrentPrompts = 0;
  let bashResult: { isError?: boolean; text?: string } | undefined;
  let editResult: { isError?: boolean; text?: string } | undefined;
  let cancelResolve: (() => void) | undefined;

  await withPiBridgeRuntime(
    {
      name: "steer-pi",
      token: "tok-steer",
      sessionId: "01a2019e-22eb-778f-8fc3-8c477c907c01",
      tools: [BASH_TOOL, EDIT_TOOL],
      runtimeOptions: { onPersistedState: (s) => persistedStates.push(s) },
      createClient: (bridge) =>
        createMockAcpClient({
          sessionId: "steer-sess-1",
          async newSession(newOpts) {
            seenSystemPromptAppends.push(newOpts.systemPromptAppend);
            return { sessionId: "steer-sess-1" };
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

            try {
              if (seenPrompts.length === 1) {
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
                const bashPromise = callBridgeTool<BridgeToolResponse>(
                  bridge,
                  "pi__bash",
                  { command: "echo ok" },
                  { token: "tok-steer", id: 1 },
                ).then((json) => {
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
                const editPromise = callBridgeTool<BridgeToolResponse>(
                  bridge,
                  "pi__edit",
                  { path: "a.txt" },
                  { token: "tok-steer", id: 2 },
                ).then((json) => {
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
        }),
    },
    async ({ bridge, streamSimple }) => {
      const turn1Messages: unknown[] = [
        {
          role: "system",
          toolsAdded: [BASH_TOOL, EDIT_TOOL],
          content: "",
          sections: { customNote: "CUSTOM_SYS_NOTE" },
          timestamp: 0,
        },
        { role: "user", content: "取消硬限，改用权重隔离", timestamp: 1 },
      ];
      const msg1 = await streamSimple(testModel(), makeTranscript(turn1Messages)).result();
      assert.equal(msg1.stopReason, "toolUse");
      const bashCall = msg1.content.find((b) => b.type === "toolCall" && b.name === "bash");
      assert.ok(bashCall && bashCall.type === "toolCall");
      while (bridge.pendingCount < 2) {
        await new Promise((r) => setTimeout(r, 5));
      }

      const msg2 = await streamSimple(
        testModel(),
        makeTranscript([
          ...turn1Messages,
          msg1,
          toolRes(bashCall.id, "bash", "检查通过", 2),
          { role: "user", content: "参数上还有什么值得优化的吗？", timestamp: 3 },
        ]),
      ).result();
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
    },
  );
});

test("mid-turn steering in acp:agy (native) interrupts in-flight and settled waves and sends steered prompt", async () => {
  for (const mode of ["inflight", "settled"] as const) {
    let promptCount = 0;
    let cancelCount = 0;
    let releasePrompt1: (() => void) | undefined;
    const seenTexts: string[] = [];

    const runtime = new AgyRuntime({
      cwd: "/work",
      toolMode: "native",
      cancelGraceMs: 100,
      checkBinary: stubCheckBinary,
      createClient: () =>
        createMockAcpClient({
          sessionId: `native-steer-${mode}`,
          cancelSession() {
            cancelCount += 1;
            releasePrompt1?.();
          },
          async prompt(_sid, blocks, opts) {
            promptCount += 1;
            seenTexts.push(blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n"));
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
      const msg1 = await streamSimple(testModel(), makeTranscript(m0)).result();
      assert.equal(msg1.stopReason, "toolUse");
      const wrapperCall = msg1.content.find((b) => b.type === "toolCall");
      assert.ok(wrapperCall);

      if (mode === "settled") {
        await new Promise((r) => setTimeout(r, 10));
      }

      const msg2 = await streamSimple(
        testModel(),
        makeTranscript([
          ...m0,
          msg1,
          toolRes(wrapperCall.id, "antigravity", "done", 2),
          { role: "user", content: "参数上还有什么值得优化的吗？", timestamp: 3 },
        ]),
      ).result();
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
  let promptCount = 0;
  let cancelCount = 0;
  let releasePrompt1: (() => void) | undefined;
  let pendingCallResult: { isError?: boolean } | undefined;
  const persisted: AgyConversationState[] = [];

  await withPiBridgeRuntime(
    {
      name: "agent-end",
      token: "tok-end",
      sessionId: "pi-agent-end",
      tools: [BASH_TOOL],
      runtimeOptions: { onPersistedState: (s) => persisted.push(s) },
      createClient: (bridge) =>
        createMockAcpClient({
          sessionId: "agent-end-sess",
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
              const json = await callBridgeTool<BridgeToolResponse>(
                bridge,
                "pi__bash",
                { command: "echo blocked" },
                { token: "tok-end", id: 1 },
              );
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
        }),
    },
    async ({ bridge, runtime, streamSimple }) => {
      const msg1 = await streamSimple(
        testModel(),
        makeTranscript([{ role: "user", content: "run blocked", timestamp: 1 }]),
      ).result();
      assert.equal(msg1.stopReason, "toolUse");
      assert.equal(bridge.pendingCount, 1);

      await runtime.settleAfterAgentEnd();
      assert.equal(bridge.pendingCount, 0);
      assert.equal(pendingCallResult?.isError, true);
      assert.equal(cancelCount, 1);
      assert.equal(persisted.length, 1);
      assert.equal(persisted[0]?.turns, 1);

      const msg2 = await streamSimple(
        testModel(),
        makeTranscript([{ role: "user", content: "next turn", timestamp: 2 }]),
      ).result();
      assert.equal(msg2.stopReason, "stop");
      assert.deepEqual(msg2.content, [{ type: "text", text: "reply:next turn" }]);
    },
  );
});

test("bridged pi__read image result strips MCP image payload and continues same ACP session with inline image blocks", async () => {
  const events: string[] = [];
  const seenPrompts: Array<{
    sessionId: string;
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  const seenSystemPromptAppends: Array<string | undefined> = [];
  let mcpToolContent: Array<{ type: string; text?: string }> | undefined;
  let releasePrompt1: (() => void) | undefined;

  await withPiBridgeRuntime(
    {
      name: "img-single",
      token: "tok-img",
      sessionId: "pi-img-1",
      tools: [READ_TOOL],
      createClient: (bridge) =>
        createMockAcpClient({
          sessionId: "img-sess-1",
          async newSession(newOpts) {
            seenSystemPromptAppends.push(newOpts.systemPromptAppend);
            return { sessionId: "img-sess-1" };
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
              const json = await callBridgeTool<BridgeToolResponse>(
                bridge,
                "pi__read",
                { path: "refs/face.jpg" },
                { token: "tok-img", id: 1 },
              );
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
        }),
    },
    async ({ streamSimple }) => {
      let messages: unknown[] = [
        {
          role: "system",
          toolsAdded: [READ_TOOL],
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

      messages = [...messages, msg1, imgRes(toolCall.id, "aW1nMQ==", "image/jpeg", 2)];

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
    },
  );
});

test("parallel bridged calls (pi__read image + pi__bash text) wait for sibling completion before image handoff", async () => {
  const events: string[] = [];
  const seenPrompts: Array<{
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  let releasePrompt1: (() => void) | undefined;

  await withPiBridgeRuntime(
    {
      name: "img-parallel",
      token: "tok-par",
      sessionId: "pi-par-1",
      tools: [READ_TOOL, BASH_TOOL],
      createClient: (bridge) =>
        createMockAcpClient({
          sessionId: "par-sess-1",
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
              const readReq = callBridgeTool(
                bridge,
                "pi__read",
                { path: "grid.png" },
                { token: "tok-par", id: 1 },
              ).then(() => {
                events.push("read_http_resolved");
                opts?.onUpdate?.({
                  sessionUpdate: "tool_call_update",
                  toolCallId: "tc-read-par",
                  status: "completed",
                });
              });

              const bashReq = (async () => {
                await new Promise((r) => setTimeout(r, 15));
                opts?.onUpdate?.({
                  sessionUpdate: "tool_call",
                  toolCallId: "tc-bash-par",
                  name: "pi__bash",
                  title: "pi__bash",
                  status: "in_progress",
                });
                await callBridgeTool(
                  bridge,
                  "pi__bash",
                  { command: "ls" },
                  { token: "tok-par", id: 2 },
                );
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
        }),
    },
    async ({ bridge, streamSimple }) => {
      let messages: unknown[] = [{ role: "user", content: "check grid and ls", timestamp: 1 }];
      const msg1 = await streamSimple(testModel(), makeTranscript(messages)).result();
      assert.equal(msg1.stopReason, "toolUse");
      const readCall = msg1.content.find((b) => b.type === "toolCall" && b.name === "read");
      assert.ok(readCall && readCall.type === "toolCall");

      while (bridge.pendingCount < 2) {
        await new Promise((r) => setTimeout(r, 5));
      }

      messages = [...messages, msg1, imgRes(readCall.id, "Z3JpZA==", "image/png", 2)];
      const msg2 = await streamSimple(testModel(), makeTranscript(messages)).result();
      assert.equal(msg2.stopReason, "toolUse");
      const bashCall = msg2.content.find((b) => b.type === "toolCall" && b.name === "bash");
      assert.ok(bashCall && bashCall.type === "toolCall");
      assert.equal(seenPrompts.length, 1);

      messages = [...messages, msg2, toolRes(bashCall.id, "bash", "file1.txt", 3)];
      const msg3 = await streamSimple(testModel(), makeTranscript(messages)).result();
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
    },
  );
});

test("serial parallel bridged pi__read image calls preserve strict image order in single continuation prompt", async () => {
  const seenPrompts: Array<{
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  const mcpResponses: Array<Array<{ type: string; text?: string }>> = [];
  let prompt1Aborts = 0;
  let releasePrompt1: (() => void) | undefined;

  await withPiBridgeRuntime(
    {
      name: "img-serial",
      token: "tok-ser",
      sessionId: "pi-ser-1",
      tools: [READ_TOOL],
      runtimeOptions: { bridgedToolAckTimeoutMs: 500, siblingToolSettleMs: 50 },
      createClient: (bridge) =>
        createMockAcpClient({
          sessionId: "ser-sess-1",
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
                  await new Promise((r) => setTimeout(r, 40));
                  if (aborted) break;
                }
                const json = await callBridgeTool<BridgeToolResponse>(
                  bridge,
                  "pi__read",
                  { path: slots[i] },
                  { token: "tok-ser", id: i + 1 },
                );
                mcpResponses.push(json.result.content);
                opts?.onUpdate?.({
                  sessionUpdate: "tool_call_update",
                  toolCallId: tcId,
                  status: "completed",
                });
                if (i + 1 < slots.length) {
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
        }),
    },
    async ({ streamSimple }) => {
      const payloads = ["aW1nMQ==", "aW1nMg==", "aW1nMw=="];
      let messages: unknown[] = [
        { role: "user", content: "read 3 images in parallel", timestamp: 1 },
      ];
      for (let i = 0; i < payloads.length; i += 1) {
        const msg = await streamSimple(testModel(), makeTranscript(messages)).result();
        assert.equal(msg.stopReason, "toolUse");
        const call = msg.content.find((b) => b.type === "toolCall" && b.name === "read");
        assert.ok(call && call.type === "toolCall");
        messages = [...messages, msg, imgRes(call.id, payloads[i]!, "image/png", i + 2)];
      }

      const finalMsg = await streamSimple(testModel(), makeTranscript(messages)).result();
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
    },
  );
});

test("mixed serial parallel bridged calls (pi__read image -> pi__bash -> pi__read image) wait without premature cancel", async () => {
  const seenPrompts: Array<{
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  let prompt1Aborts = 0;
  let releasePrompt1: (() => void) | undefined;

  await withPiBridgeRuntime(
    {
      name: "img-mixed-ser",
      token: "tok-mix",
      sessionId: "pi-mix-1",
      tools: [READ_TOOL, BASH_TOOL],
      runtimeOptions: { bridgedToolAckTimeoutMs: 500, siblingToolSettleMs: 50 },
      createClient: (bridge) =>
        createMockAcpClient({
          sessionId: "mix-sess-1",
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
                await callBridgeTool(bridge, step.name, step.args, { token: "tok-mix", id: i + 1 });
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
        }),
    },
    async ({ streamSimple }) => {
      let messages: unknown[] = [{ role: "user", content: "read, bash, read", timestamp: 1 }];

      const msg1 = await streamSimple(testModel(), makeTranscript(messages)).result();
      const read1Call = msg1.content.find((b) => b.type === "toolCall" && b.name === "read");
      assert.ok(read1Call && read1Call.type === "toolCall");
      messages = [...messages, msg1, imgRes(read1Call.id, "Zmlyc3Q=", "image/png", 2)];

      const msg2 = await streamSimple(testModel(), makeTranscript(messages)).result();
      const bashCall = msg2.content.find((b) => b.type === "toolCall" && b.name === "bash");
      assert.ok(bashCall && bashCall.type === "toolCall");
      messages = [...messages, msg2, toolRes(bashCall.id, "bash", "hi", 3)];

      const msg3 = await streamSimple(testModel(), makeTranscript(messages)).result();
      const read2Call = msg3.content.find((b) => b.type === "toolCall" && b.name === "read");
      assert.ok(read2Call && read2Call.type === "toolCall");
      messages = [...messages, msg3, imgRes(read2Call.id, "c2Vjb25k", "image/png", 4)];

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
    },
  );
});

test("stuck bridged tool ack timeout falls through to image continuation without looping", async () => {
  const seenPrompts: Array<{
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  let releasePrompt1: (() => void) | undefined;

  await withPiBridgeRuntime(
    {
      name: "img-acktimeout",
      token: "tok-ack-timeout",
      sessionId: "pi-ack-timeout-1",
      tools: [READ_TOOL],
      runtimeOptions: { bridgedToolAckTimeoutMs: 40, siblingToolSettleMs: 20 },
      createClient: (bridge) =>
        createMockAcpClient({
          sessionId: "ack-timeout-sess-1",
          async prompt(_sid, blocks, opts) {
            seenPrompts.push({ blocks });
            if (seenPrompts.length === 1) {
              opts?.signal?.addEventListener("abort", () => releasePrompt1?.(), { once: true });
              opts?.onUpdate?.({
                sessionUpdate: "tool_call",
                toolCallId: "tc-stuck-1",
                name: "pi__read",
                title: "pi__read",
                status: "in_progress",
              });
              await callBridgeTool(
                bridge,
                "pi__read",
                { path: "stuck.png" },
                { token: "tok-ack-timeout", id: 1 },
              );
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
        }),
    },
    async ({ streamSimple }) => {
      let messages: unknown[] = [{ role: "user", content: "inspect stuck.png", timestamp: 1 }];
      const msg1 = await streamSimple(testModel(), makeTranscript(messages)).result();
      const readCall = msg1.content.find((b) => b.type === "toolCall");
      assert.ok(readCall && readCall.type === "toolCall");

      messages = [...messages, msg1, imgRes(readCall.id, "c3R1Y2s=", "image/png", 2)];
      const msg2 = await streamSimple(testModel(), makeTranscript(messages)).result();
      assert.equal(msg2.stopReason, "stop");
      assert.deepEqual(msg2.content, [{ type: "text", text: "ack-timeout-recovered" }]);
      assert.equal(seenPrompts.length, 2);
      assert.deepEqual(seenPrompts[1]?.blocks[1], {
        type: "image",
        data: "c3R1Y2s=",
        mimeType: "image/png",
      });
    },
  );
});

test("text-only model omits bridged tool images over MCP without cancelling the active ACP turn", async () => {
  let promptCalls = 0;
  let cancelCalls = 0;
  let mcpToolContent: Array<{ type: string; text?: string }> | undefined;
  const textOnlyModel: Model<Api> = { ...testModel(), input: ["text"] };

  await withPiBridgeRuntime(
    {
      name: "img-textonly",
      token: "tok-txt",
      sessionId: "pi-txt-1",
      tools: [READ_TOOL],
      createClient: (bridge) =>
        createMockAcpClient({
          sessionId: "txt-sess-1",
          cancelSession() {
            cancelCalls += 1;
          },
          async prompt(_sid, _blocks, opts) {
            promptCalls += 1;
            const json = await callBridgeTool<BridgeToolResponse>(
              bridge,
              "pi__read",
              { path: "pic.png" },
              { token: "tok-txt", id: 1 },
            );
            mcpToolContent = json.result.content;
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "text-only-ok" },
            });
            return { stopReason: "end_turn" };
          },
        }),
    },
    async ({ streamSimple }) => {
      let messages: unknown[] = [{ role: "user", content: "read pic.png", timestamp: 1 }];
      const msg1 = await streamSimple(textOnlyModel, makeTranscript(messages)).result();
      assert.equal(msg1.stopReason, "toolUse");
      const toolCall = msg1.content.find((b) => b.type === "toolCall");
      assert.ok(toolCall && toolCall.type === "toolCall");

      messages = [...messages, msg1, imgRes(toolCall.id, "cGlj", "image/png", 2)];
      const msg2 = await streamSimple(textOnlyModel, makeTranscript(messages)).result();
      assert.equal(msg2.stopReason, "stop");
      assert.deepEqual(msg2.content, [{ type: "text", text: "text-only-ok" }]);
      assert.equal(promptCalls, 1);
      assert.equal(cancelCalls, 0);
      assert.deepEqual(mcpToolContent, [
        { type: "text", text: "Read image file [image/png]" },
        { type: "text", text: "(1 image(s) omitted — this agy request is text-only)" },
      ]);
    },
  );
});

test("bridged image handoff on Turn 1 preserves ACP session when branchEntries already include live assistant/toolResult", async () => {
  const seenPrompts: Array<{
    sessionId: string;
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  let newSessionCalls = 0;
  let closeSessionCalls = 0;
  let releasePrompt1: (() => void) | undefined;
  const branchEntries: Array<Record<string, unknown>> = [
    { type: "session" },
    { type: "model_change" },
    { type: "message", message: { role: "user" } },
  ];

  await withPiBridgeRuntime(
    {
      name: "img-livebranch",
      token: "tok-live-img",
      sessionId: "pi-324c5bde",
      tools: [READ_TOOL],
      getBranchEntries: () => branchEntries as never,
      getAllEntries: () => branchEntries as never,
      createClient: (bridge) =>
        createMockAcpClient({
          async newSession() {
            newSessionCalls += 1;
            return { sessionId: `live-img-sess-${newSessionCalls}` };
          },
          async resumeSession() {
            throw new Error("should reuse live session without resume");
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
              opts?.signal?.addEventListener("abort", () => releasePrompt1?.(), { once: true });
              opts?.onUpdate?.({
                sessionUpdate: "tool_call",
                toolCallId: "tc-img-live",
                name: "pi__read",
                title: "pi__read",
                status: "in_progress",
              });
              await callBridgeTool(
                bridge,
                "pi__read",
                { path: "01-new-app-dialog.png" },
                { token: "tok-live-img", id: 1 },
              );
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
        }),
    },
    async ({ streamSimple }) => {
      const initialMessages: unknown[] = [
        {
          role: "system",
          toolsAdded: [READ_TOOL],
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

      const toolResultMsg = imgRes(toolCall.id, "cG5n", "image/png", 2);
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
    },
  );
});

test("mid-turn steering after subagent-notify keeps existing Turn N ACP session intact without re-seeding", async () => {
  const seenPrompts: Array<{ sessionId: string; text: string }> = [];
  let newSessionCalls = 0;
  let resumeCalls = 0;
  let closeSessionCalls = 0;
  let releasePrompt1: (() => void) | undefined;

  const branchEntries: Array<Record<string, unknown>> = [
    {
      type: "custom",
      customType: AGY_STATE_ENTRY_TYPE,
      data: {
        version: 1,
        kind: "conversation",
        toolMode: "pi",
        sessionId: "pi-01a20b48",
        conversationId: "0f683650-live",
        cwd: "/work",
        turns: 4,
      },
    },
    { type: "custom_message", customType: "subagent-notify" },
  ];

  await withPiBridgeRuntime(
    {
      name: "steer-livebranch",
      token: "tok-steer-live",
      sessionId: "pi-01a20b48",
      tools: [BASH_TOOL],
      getBranchEntries: () => branchEntries as never,
      getAllEntries: () => branchEntries as never,
      createClient: (bridge) =>
        createMockAcpClient({
          async newSession() {
            newSessionCalls += 1;
            return { sessionId: `unexpected-new-${newSessionCalls}` };
          },
          async resumeSession(opts) {
            resumeCalls += 1;
            return { sessionId: opts.sessionId };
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
              opts?.signal?.addEventListener("abort", () => releasePrompt1?.(), { once: true });
              opts?.onUpdate?.({
                sessionUpdate: "tool_call",
                toolCallId: "tc-bash-live",
                name: "pi__bash",
                title: "pi__bash",
                status: "in_progress",
              });
              await callBridgeTool(
                bridge,
                "pi__bash",
                { command: "git status" },
                { token: "tok-steer-live", id: 1 },
              );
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
        }),
    },
    async ({ streamSimple }) => {
      const turnMessages: unknown[] = [
        {
          role: "system",
          toolsAdded: [BASH_TOOL],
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

      const toolResultMsg = toolRes(bashCall.id, "bash", "clean", 2);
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
    },
  );
});

test("forced new ACP session during image handoff seeds history, customSys, manifest, and inline images", async () => {
  const seenPrompts: Array<{
    sessionId: string;
    blocks: ReadonlyArray<{ type: string; text?: string; data?: string; mimeType?: string }>;
  }> = [];
  const seenSystemPromptAppends: Array<string | undefined> = [];
  let newSessionCalls = 0;
  const branchEntries: Array<Record<string, unknown>> = [
    { type: "message", message: { role: "user" } },
  ];

  await withPiBridgeRuntime(
    {
      name: "img-fallback",
      token: "tok-fallback",
      sessionId: "pi-img-fb",
      tools: [READ_TOOL],
      runtimeOptions: { cancelGraceMs: 10 },
      getBranchEntries: () => branchEntries as never,
      getAllEntries: () => branchEntries as never,
      createClient: (bridge) => {
        let alive = true;
        return createMockAcpClient({
          get isAlive() {
            return alive;
          },
          async newSession(newOpts) {
            newSessionCalls += 1;
            seenSystemPromptAppends.push(newOpts.systemPromptAppend);
            return { sessionId: `fallback-sess-${newSessionCalls}` };
          },
          async resumeSession() {
            throw new Error("cannot resume disposed session");
          },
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
              await callBridgeTool(
                bridge,
                "pi__read",
                { path: "shot.png" },
                { token: "tok-fallback", id: 1 },
              );
              opts?.onUpdate?.({
                sessionUpdate: "tool_call_update",
                toolCallId: "tc-img-fb",
                status: "completed",
              });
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
        });
      },
    },
    async ({ streamSimple }) => {
      const messages: unknown[] = [
        {
          role: "system",
          toolsAdded: [READ_TOOL],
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

      const toolResultMsg = imgRes(toolCall.id, "ZmFsbGJhY2s=", "image/png", 2);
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
    },
  );
});

test("bridged pi__read staged PDF, audio, and mixed image+PDF continuations preserve order across continuation and steering", async () => {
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

  await withPiBridgeRuntime(
    {
      name: "staged-media",
      token: "tok-media",
      sessionId: "pi-staged-media",
      tools: [READ_TOOL, BASH_TOOL],
      createClient: (bridge) =>
        createMockAcpClient({
          sessionId: "media-sess-1",
          cancelSession() {
            releasePrompt?.();
          },
          async prompt(_sid, blocks, opts) {
            promptIndex += 1;
            seenPrompts.push(blocks as (typeof seenPrompts)[number]);
            if (promptIndex === 1 || promptIndex === 2) {
              let aborted = Boolean(opts?.signal?.aborted);
              let releaseLocal: (() => void) | undefined;
              const finishPrompt = () => {
                aborted = true;
                releaseLocal?.();
              };
              releasePrompt = finishPrompt;
              opts?.signal?.addEventListener("abort", finishPrompt, { once: true });

              const invokeBridge = async (
                id: number,
                tcId: string,
                tool: string,
                args: Record<string, unknown>,
              ) => {
                opts?.onUpdate?.({
                  sessionUpdate: "tool_call",
                  toolCallId: tcId,
                  name: tool,
                  title: tool,
                  status: "in_progress",
                });
                const json = await callBridgeTool<BridgeToolResponse>(bridge, tool, args, {
                  token: "tok-media",
                  id,
                });
                mcpResponses.push(json.result.content);
                opts?.onUpdate?.({
                  sessionUpdate: "tool_call_update",
                  toolCallId: tcId,
                  status: "completed",
                });
                await new Promise((r) => setTimeout(r, 5));
              };

              if (promptIndex === 1) {
                await invokeBridge(1, "tc-1", "pi__read", { path: "docs/architecture.png" });
                await invokeBridge(2, "tc-2", "pi__read", { path: "docs/spec.pdf" });
                await invokeBridge(3, "tc-3", "pi__read", { path: "audio/beep.wav" });
                await invokeBridge(4, "tc-4", "pi__bash", { command: "echo ok" });
              } else {
                await invokeBridge(5, "tc-steer", "pi__read", { path: "docs/steered.pdf" });
              }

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
        }),
    },
    async ({ runtime, streamSimple }) => {
      const pdfBlock = {
        type: "resource" as const,
        resource: {
          uri: "file:///work/docs/spec.pdf",
          mimeType: "application/pdf",
          blob: "JVBERi0=",
        },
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
          const callPath =
            typeof call.arguments.path === "string" ? call.arguments.path : undefined;
          if (callPath === "docs/architecture.png") {
            resultsForWave.push(imgRes(call.id, "aW1n", "image/jpeg", ts++));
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
            resultsForWave.push(
              toolRes(call.id, "read", "Read PDF file [application/pdf] (5 B)", ts++),
            );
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
            resultsForWave.push(
              toolRes(call.id, "read", "Read audio file [audio/wav] (4 B)", ts++),
            );
          } else {
            resultsForWave.push(toolRes(call.id, "bash", "ok", ts++));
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
        toolRes(call2.id, "read", "Read PDF file [application/pdf] (5 B)", ts++),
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
    },
  );
});

test("Issue #1: orphaned bridged tool disconnect aborts stalled prompt, rejects racing calls, and continues on same sessionId (with or without steer) while queued disconnect never aborts", async () => {
  // 1a. Active executing bridged call disconnects -> racing call-2 rejected -> continuation on same ACP sessionId.
  {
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

    await withPiBridgeRuntime(
      {
        name: "orphan-1a",
        token: "tok-orphan-1a",
        sessionId: "pi-orphan-1a",
        tools: [BASH_TOOL, EDIT_TOOL],
        getBranchEntries: () => branchEntries as never,
        runtimeOptions: {
          cancelGraceMs: 500,
          bridgedToolAckTimeoutMs: 500,
          onPersistedState: (s) => {
            branchEntries.push({
              type: "custom",
              id: `st-${++stSeq}`,
              customType: AGY_STATE_ENTRY_TYPE,
              data: s,
            });
          },
        },
        createClient: (bridge) =>
          createMockAcpClient({
            async newSession() {
              newSessionCount += 1;
              return { sessionId: "sess-orphan-1" };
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
                req1 = openDisconnectableBridgeCall(bridge, "tok-orphan-1a", 1, "pi__bash", {
                  command: "long-cmd",
                });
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
          }),
      },
      async ({ bridge, runtime, streamSimple, token }) => {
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

        req1!.destroy();
        while (cancelCount < 1) {
          await new Promise((r) => setTimeout(r, 5));
        }

        const racingJson = await callBridgeTool<{
          result: { content: Array<{ text: string }>; isError: boolean };
        }>(bridge, "pi__edit", { path: "x.txt" }, { token, id: 2 });
        assert.equal(racingJson.result.isError, true);
        assert.equal(
          racingJson.result.content[0]?.text,
          "antigravity: previous tool call is still executing in pi; waiting for it to finish before continuing.",
        );
        assert.deepEqual(bridge.pendingCallIds, []);

        releasePrompt1?.();
        while (!prompt1Settled) {
          await new Promise((r) => setTimeout(r, 5));
        }

        const tr1 = toolRes(bashCall.id, "bash", "build finished ok", 2);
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
      },
    );
  }

  // 1b. Orphaned disconnect combined with a concurrent user steer includes BOTH orphaned result and user steer.
  {
    const seenPrompts: Array<{ sessionId: string; text: string }> = [];
    let newSessionCount = 0;
    let cancelCount = 0;
    let req1: http.ClientRequest | undefined;
    let releasePrompt1: (() => void) | undefined;

    await withPiBridgeRuntime(
      {
        name: "orphan-1b",
        token: "tok-orphan-1b",
        sessionId: "pi-orphan-1b",
        tools: [BASH_TOOL],
        runtimeOptions: { cancelGraceMs: 500 },
        createClient: (bridge) =>
          createMockAcpClient({
            async newSession() {
              newSessionCount += 1;
              return { sessionId: "sess-orphan-steer" };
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
                req1 = openDisconnectableBridgeCall(bridge, "tok-orphan-1b", 1, "pi__bash", {
                  command: "test-cmd",
                });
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
          }),
      },
      async ({ bridge, runtime, streamSimple }) => {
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
            toolRes(bashCall.id, "bash", "stderr line 42", 2),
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
      },
    );
  }

  // 1c. Queued-but-undrained bridge call disconnects cleanly without aborting the turn.
  {
    let cancelCount = 0;
    let allowCall2: (() => void) | undefined;
    const call2Gate = new Promise<void>((resolve) => {
      allowCall2 = resolve;
    });
    let req2: http.ClientRequest | undefined;

    await withPiBridgeRuntime(
      {
        name: "orphan-1c",
        token: "tok-orphan-1c",
        sessionId: "pi-orphan-1c",
        tools: [BASH_TOOL, EDIT_TOOL],
        runtimeOptions: { bridgedToolAckTimeoutMs: 500 },
        createClient: (bridge) =>
          createMockAcpClient({
            sessionId: "sess-orphan-queue",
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
              const call1Promise = callBridgeTool(
                bridge,
                "pi__bash",
                { command: "echo ok" },
                { token: "tok-orphan-1c", id: 1 },
              );
              await call2Gate;
              req2 = openDisconnectableBridgeCall(bridge, "tok-orphan-1c", 2, "pi__edit", {
                path: "unused.txt",
              });

              await call1Promise;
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
          }),
      },
      async ({ bridge, runtime, streamSimple }) => {
        const u1 = { role: "user", content: "run bash", timestamp: 1 };
        const msg1 = await streamSimple(testModel(), makeTranscript([u1])).result();
        assert.equal(msg1.stopReason, "toolUse");
        const bashCall = msg1.content.find((b) => b.type === "toolCall");
        assert.ok(bashCall && bashCall.type === "toolCall");

        allowCall2?.();
        while (bridge.pendingCallIds.length < 2) {
          await new Promise((r) => setTimeout(r, 5));
        }

        req2!.destroy();
        while (bridge.pendingCallIds.length > 1) {
          await new Promise((r) => setTimeout(r, 5));
        }
        await new Promise((r) => setTimeout(r, 20));
        assert.equal(cancelCount, 0);

        const msg2 = await streamSimple(
          testModel(),
          makeTranscript([u1, msg1, toolRes(bashCall.id, "bash", "ok", 2)]),
        ).result();
        assert.equal(msg2.stopReason, "stop");
        assert.deepEqual(msg2.content, [{ type: "text", text: "all done" }]);
        assert.equal(cancelCount, 0);
        await runtime.settleAfterAgentEnd();
      },
    );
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
  const pendingStates: unknown[] = [];
  let newSessionCount = 0;
  let closeSessionCount = 0;
  let stSeq = 0;
  let releaseAbortedPrompt: (() => void) | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    toolMode: "native",
    cancelGraceMs: 500,
    ensureBridge: async () => true,
    checkBinary: stubCheckBinary,
    onPersistedState: (s) => pendingStates.push(s),
    createClient: () =>
      createMockAcpClient({
        async newSession() {
          newSessionCount += 1;
          return { sessionId: "sess-keep-1" };
        },
        async closeSession() {
          closeSessionCount += 1;
        },
        cancelSession() {
          releaseAbortedPrompt?.();
        },
        async prompt(sid, blocks, opts) {
          seenPrompts.push({
            sessionId: sid,
            text: blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n"),
          });
          if (seenPrompts.length === 1) {
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "first turn done" },
            });
            return { stopReason: "end_turn" };
          }
          if (seenPrompts.length === 2) {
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
    assert.equal(pendingStates.length, 0);
    assert.equal(stSeq, 1);
    branchEntries.push({ type: "message", id: "a2-abort", message: msg2 as never });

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
  const seenPrompts: Array<{ sessionId: string; text: string }> = [];
  let newSessionCount = 0;
  let call2ErrorText: string | undefined;
  let releasePrompt1: (() => void) | undefined;

  await withPiBridgeRuntime(
    {
      name: "steer-race",
      token: "tok-steer-race",
      sessionId: "pi-steer-race",
      tools: [BASH_TOOL, EDIT_TOOL],
      runtimeOptions: { bridgedToolAckTimeoutMs: 500, cancelGraceMs: 500 },
      createClient: (bridge) =>
        createMockAcpClient({
          async newSession() {
            newSessionCount += 1;
            return { sessionId: "sess-steer-race" };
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
              opts?.signal?.addEventListener("abort", () => releasePrompt1?.(), { once: true });
              opts?.onUpdate?.({
                sessionUpdate: "tool_call",
                toolCallId: "tc-bash-1",
                name: "pi__bash",
                title: "pi__bash",
                status: "in_progress",
              });
              await callBridgeTool(
                bridge,
                "pi__bash",
                { command: "echo step1" },
                { token: "tok-steer-race", id: 1 },
              );

              const json2 = await callBridgeTool<{
                result: { content: Array<{ text: string }>; isError: boolean };
              }>(bridge, "pi__edit", { path: "a.txt" }, { token: "tok-steer-race", id: 2 });
              assert.equal(json2.result.isError, true);
              call2ErrorText = json2.result.content[0]?.text;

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
        }),
    },
    async ({ runtime, streamSimple }) => {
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
          toolRes(bashCall.id, "bash", "bash done", 2),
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
    },
  );
});
