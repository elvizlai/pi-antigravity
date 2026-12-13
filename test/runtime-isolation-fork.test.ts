import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { setTimeout as delay } from "node:timers/promises";
import type antigravityExtension from "../index.ts";
import { createAntigravityExtension } from "../index.ts";
import { ACP_INVALID_PARAMS_CODE, type AcpHttpMcpServer } from "../src/acp/client.ts";
import { MAX_AGY_PROMPT_BYTES } from "../src/provider/prompt.ts";
import { AgyRuntime } from "../src/provider/runtime.ts";
import { AGY_STATE_ENTRY_TYPE, type AgyConversationState } from "../src/provider/state.ts";
import { createAntigravityStreamSimple } from "../src/provider/stream.ts";
import { AgyReplayStore } from "../src/provider/turn.ts";
import {
  createMockAcpClient,
  makeTranscript,
  startTestBridge,
  stubCheckBinary,
  testModel,
} from "./runtime-test-helpers.ts";

test("compaction isolates summarization on ephemeral clients and resets main ACP session with seeded history", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-compact-agents-"));
  const persisted: AgyConversationState[] = [];
  const mainSessionPrompts: Array<{ sessionId: string; text: string }> = [];
  const ephemeralClients: Array<{
    mcpServerCounts: number[];
    closedCount: number;
    disposed: boolean;
    promptTexts: string[];
  }> = [];
  const closedMainSessions: string[] = [];
  let mainSeq = 0;
  let ephSeq = 0;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    toolMode: "native",
    checkBinary: stubCheckBinary,
    onPersistedState: (s) => persisted.push(s),
    createClient: (opts) => {
      if (opts.agentName) {
        const record = {
          mcpServerCounts: [] as number[],
          closedCount: 0,
          disposed: false,
          promptTexts: [] as string[],
        };
        ephemeralClients.push(record);
        return createMockAcpClient({
          async newSession(newOpts) {
            ephSeq += 1;
            record.mcpServerCounts.push(newOpts.mcpServers?.length ?? 0);
            return { sessionId: `eph-${ephSeq}` };
          },
          async resumeSession() {
            throw new Error("ephemeral client must not resume");
          },
          async closeSession() {
            record.closedCount += 1;
          },
          async prompt(_sid, blocks, promptOpts) {
            record.promptTexts.push(
              blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n"),
            );
            promptOpts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "## Goal\nCompacted summary" },
            });
            return {
              stopReason: "end_turn",
              usage: { inputTokens: 1200, outputTokens: 200, totalTokens: 1400 },
            };
          },
          onDispose() {
            record.disposed = true;
          },
        });
      }

      return createMockAcpClient({
        async newSession() {
          mainSeq += 1;
          return { sessionId: `acp-main-${mainSeq}` };
        },
        async closeSession(sid) {
          closedMainSessions.push(sid);
        },
        async prompt(sid, blocks, promptOpts) {
          mainSessionPrompts.push({
            sessionId: sid,
            text: blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n"),
          });
          const used = sid === "acp-main-1" ? 415_160 : 24_800;
          promptOpts?.onUpdate?.({ sessionUpdate: "usage_update", used, size: 1_048_576 });
          promptOpts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: `reply from ${sid}` },
          });
          return {
            stopReason: "end_turn",
            usage: { inputTokens: used - 100, outputTokens: 100, totalTokens: used },
          };
        },
      });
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
    const t1 = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "initial task", timestamp: 1 }]),
      { sessionId: "pi-01a2069c" },
    ).result();
    assert.equal(t1.usage.totalTokens, 415_160);
    assert.equal(persisted[0]?.conversationId, "acp-main-1");
    branchEntries.push({ type: "custom", customType: AGY_STATE_ENTRY_TYPE, data: persisted[0] });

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
    assert.equal(ephemeralClients.length, 1);
    assert.deepEqual(ephemeralClients[0]?.mcpServerCounts, [0, 0]);
    assert.equal(ephemeralClients[0]?.closedCount, 2);
    assert.equal(ephemeralClients[0]?.disposed, false);
    assert.equal(mainSessionPrompts.length, 1);
    assert.equal(persisted.length, 1);

    branchEntries.push({ type: "compaction", summary: "Compacted summary" });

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
      { sessionId: "pi-01a2069c", onPayload: (payload) => structuredClone(payload) },
    ).result();
    assert.deepEqual(closedMainSessions, ["acp-main-1"]);
    assert.equal(t2.usage.totalTokens, 24_800);
    assert.equal(mainSessionPrompts[1]?.sessionId, "acp-main-2");
    assert.match(mainSessionPrompts[1]?.text ?? "", /<conversation_history>/);
    assert.match(mainSessionPrompts[1]?.text ?? "", /Goal: fix video pipeline/);
    assert.match(mainSessionPrompts[1]?.text ?? "", /Kept reply before compact/);
    assert.match(mainSessionPrompts[1]?.text ?? "", /continue after compact$/);
    assert.equal(persisted[1]?.conversationId, "acp-main-2");
  } finally {
    await runtime.dispose();
    assert.equal(ephemeralClients[0]?.disposed, true);
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("side-thread isolation, /agy-reset skip-seed, and /tree rewind invalidation behave cleanly", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-iso-agents-"));
  const mainPrompts: Array<{ sessionId: string; text: string }> = [];
  const ephemeralPrompts: string[] = [];
  let mainSeq = 0;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    toolMode: "native",
    checkBinary: stubCheckBinary,
    createClient: (opts) => {
      const isEphemeral = Boolean(opts.agentName);
      return createMockAcpClient({
        async newSession() {
          if (isEphemeral) return { sessionId: `eph-${ephemeralPrompts.length + 1}` };
          mainSeq += 1;
          return { sessionId: `main-${mainSeq}` };
        },
        async prompt(sid, blocks, promptOpts) {
          const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
          if (isEphemeral) ephemeralPrompts.push(text);
          else mainPrompts.push({ sessionId: sid, text });
          promptOpts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "ok" },
          });
          return { stopReason: "end_turn", usage: { totalTokens: 100 } };
        },
      });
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

    branchEntries = [
      {
        type: "custom",
        customType: AGY_STATE_ENTRY_TYPE,
        data: { version: 1, kind: "reset", sessionId: "pi-main", cwd: "/work" },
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
    assert.equal(mainPrompts[0]?.text, "fresh after reset");

    const markerT1 = {
      type: "custom",
      customType: AGY_STATE_ENTRY_TYPE,
      data: {
        version: 1,
        kind: "conversation",
        toolMode: "native",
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
        toolMode: "native",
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
    assert.equal(mainPrompts[1]?.sessionId, "main-2");
    assert.match(mainPrompts[1]?.text ?? "", /reply at turn 1/);
    assert.match(mainPrompts[1]?.text ?? "", /new branch question$/);
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("large systemPromptAppend plus >200KB history stays within MAX_AGY_PROMPT_BYTES on main and ephemeral turns", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-budget-agents-"));
  const seenMainTexts: string[] = [];
  const seenEphemeralTexts: string[] = [];
  const mainSystemPromptAppends: string[] = [];
  const ephemeralSystemPromptAppends: string[] = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    toolMode: "native",
    checkBinary: stubCheckBinary,
    createClient: (opts) => {
      const isEphemeral = Boolean(opts.agentName);
      return createMockAcpClient({
        async newSession(newOpts) {
          if (newOpts.systemPromptAppend !== undefined) {
            (isEphemeral ? ephemeralSystemPromptAppends : mainSystemPromptAppends).push(
              newOpts.systemPromptAppend,
            );
          }
          return { sessionId: isEphemeral ? "eph-budget" : "main-budget" };
        },
        async prompt(_sid, blocks, promptOpts) {
          const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
          (isEphemeral ? seenEphemeralTexts : seenMainTexts).push(text);
          promptOpts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "ok" },
          });
          return { stopReason: "end_turn", usage: { totalTokens: 100 } };
        },
      });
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
      { role: "system", content: "", sections: { project_context: bigSystem }, timestamp: 0 },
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
    assert.ok(Buffer.byteLength(seenMainTexts[0] ?? "", "utf8") <= MAX_AGY_PROMPT_BYTES);
    assert.match(mainSystemPromptAppends[0] ?? "", /^SYS_HEADER[\s\S]*SYS_FOOTER$/);
    assert.match(seenMainTexts[0] ?? "", /RECENT_KEPT_TURN[\s\S]*FINAL_COMPLETE_LIVE_PROMPT$/);

    const ephMsg = await streamSimple(testModel(), makeTranscript(largeMessages), {
      sessionId: "pi-budget-side",
    }).result();
    assert.equal(ephMsg.stopReason, "stop");
    assert.ok(Buffer.byteLength(seenEphemeralTexts[0] ?? "", "utf8") <= MAX_AGY_PROMPT_BYTES);
    assert.match(ephemeralSystemPromptAppends[0] ?? "", /SYS_HEADER[\s\S]*SYS_FOOTER/);
    assert.match(seenEphemeralTexts[0] ?? "", /RECENT_KEPT_TURN[\s\S]*FINAL_COMPLETE_LIVE_PROMPT$/);
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("watchdog-style auxiliary turn sharing main sessionId isolates ACP + MCP bridge across tool waves", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-aux-watchdog-"));
  const mainBridge = await startTestBridge("pi-main-watchdog", [
    { name: "read", description: "Read", parameters: {} },
    { name: "bash", description: "Bash", parameters: {} },
  ]);

  const mainCalls: string[] = [];
  let auxClientsCreated = 0;
  let auxBridgeUrl = "";
  let auxToolList: string[] = [];
  let auxClosed = false;
  let auxDisposed = false;
  let auxAgentDirExistsDuringPrompt = false;

  const postBridgeRpc = async (server: AcpHttpMcpServer, payload: Record<string, unknown>) => {
    const headers: Record<string, string> = { "content-type": "application/json" };
    for (const h of server.headers) headers[h.name] = h.value;
    const res = await fetch(server.url, { method: "POST", headers, body: JSON.stringify(payload) });
    assert.equal(res.status, 200);
    return (await res.json()) as Record<string, unknown>;
  };

  const runtime = new AgyRuntime({
    cwd: "/work",
    bridge: mainBridge,
    agentsDir,
    toolMode: "pi",
    checkBinary: stubCheckBinary,
    createClient(opts) {
      let auxMcpServer: AcpHttpMcpServer | undefined;
      let isAux = false;
      return createMockAcpClient({
        async newSession(sessionOpts) {
          const candidate = sessionOpts.mcpServers?.[0];
          if (candidate?.name.startsWith("pi-aux-")) {
            isAux = true;
            auxClientsCreated += 1;
            auxMcpServer = candidate;
            assert.deepEqual(auxMcpServer._meta, { antigravity: { forceAllToolsEager: true } });
            auxBridgeUrl = auxMcpServer.url;
            auxAgentDirExistsDuringPrompt = fs.existsSync(
              path.join(agentsDir, opts.agentName ?? ""),
            );
            return { sessionId: "conv-aux-1" };
          }
          isAux = false;
          return { sessionId: "conv-main-1" };
        },
        async resumeSession() {
          if (isAux) throw new Error("auxiliary client must never resume");
          return { sessionId: "conv-main-1" };
        },
        async closeSession() {
          if (isAux) auxClosed = true;
        },
        async prompt(_sid, blocks, promptOpts) {
          if (!isAux) {
            mainCalls.push(blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n"));
            promptOpts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "MAIN_OK" },
            });
            return { stopReason: "end_turn" };
          }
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
        onDispose() {
          if (isAux) auxDisposed = true;
        },
      });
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
    const tc1 = w1.content.find((b) => b.type === "toolCall");
    assert.ok(tc1 && tc1.type === "toolCall");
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
    const tc2 = w2.content.find((b) => b.type === "toolCall");
    assert.ok(tc2 && tc2.type === "toolCall");

    const w3 = await streamSimple(
      testModel(),
      makeTranscript([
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
      ]),
      { sessionId: "pi-main" },
    ).result();
    assert.equal(w3.stopReason, "stop");
    assert.equal(w3.content[0]?.type === "text" ? w3.content[0].text : "", "WATCHDOG_DONE");
    assert.equal(auxClientsCreated, 1);
    assert.notEqual(auxBridgeUrl, mainBridge.url);
    assert.deepEqual(auxToolList, ["pi__read", "pi__watchdog_diff", "pi__watchdog_warn"]);
    assert.equal(auxAgentDirExistsDuringPrompt, true);
    assert.equal(auxClosed, true);
    assert.equal(auxDisposed, false);
    assert.equal(runtime.conversationId, "conv-main-1");
    assert.equal(mainCalls.length, 1);
  } finally {
    await runtime.dispose();
    assert.equal(auxDisposed, true);
    assert.deepEqual(
      fs.readdirSync(agentsDir).filter((name) => name.startsWith("pi-tools-")),
      [],
    );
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
    checkBinary: stubCheckBinary,
    createClient() {
      let auxMcpServer: AcpHttpMcpServer | undefined;
      return createMockAcpClient({
        async newSession(sessionOpts) {
          auxMcpServer = sessionOpts.mcpServers?.[0];
          return { sessionId: "conv-aux-abort" };
        },
        async resumeSession() {
          throw new Error("must not resume");
        },
        async prompt(_sid, _blocks, promptOpts) {
          try {
            assert.ok(auxMcpServer);
            const headers: Record<string, string> = { "content-type": "application/json" };
            for (const h of auxMcpServer.headers) headers[h.name] = h.value;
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
            auxHttpErrorResult = ((await res.json()) as { result: { isError: boolean } }).result
              .isError;
            return { stopReason: promptOpts?.signal?.aborted ? "cancelled" : "end_turn" };
          } finally {
            auxPromptFinished = true;
          }
        },
        onDispose() {
          auxDisposed = true;
        },
      });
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
  const launched: Array<{ agentName: string; mcpServerName: string; mcpCount: number }> = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    checkBinary: stubCheckBinary,
    createClient: (opts) =>
      createMockAcpClient({
        async newSession(sessionOpts) {
          launched.push({
            agentName: opts.agentName ?? "",
            mcpServerName: sessionOpts.mcpServers?.[0]?.name ?? "",
            mcpCount: sessionOpts.mcpServers?.length ?? 0,
          });
          return { sessionId: `conv-${launched.length}` };
        },
        async resumeSession() {
          throw new Error("must not resume");
        },
        async prompt(_sid, _blocks, promptOpts) {
          promptOpts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "OK" },
          });
          return { stopReason: "end_turn" };
        },
      }),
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
    assert.match(launched[0]?.agentName ?? "", /^pi-tools-/);
    assert.match(launched[0]?.mcpServerName ?? "", /^pi-aux-/);
    assert.equal(launched[0]?.mcpCount, 1);
    assert.match(launched[1]?.agentName ?? "", /^pi-tools-/);
    assert.equal(launched[1]?.mcpCount, 0);
  } finally {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("agy 1.5.28 per-turn session/fork supports /fork, /tree rewinds, retry reuse, and -32602 fallback", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-perturn-agents-"));
  const tmpSessionsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-perturn-jsonl-"));

  try {
    // 1. In-session /tree rewind + retry reuse + -32602 fallback.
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
      toolMode: "native",
      checkBinary: stubCheckBinary,
      onPersistedState: (s) => persisted.push(s),
      createClient: () => {
        clientCreates += 1;
        return createMockAcpClient({
          async initialize() {
            return { protocolVersion: 1, agentCapabilities: { sessionCapabilities: { fork: {} } } };
          },
          async newSession() {
            newSeq += 1;
            const id = `agy-new-${newSeq}`;
            newCalls.push(id);
            return { sessionId: id };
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
          async prompt(sid, blocks, opts) {
            const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
            prompts.push({ sessionId: sid, text });
            if (text === "abort-me") {
              opts?.onUpdate?.({
                sessionUpdate: "agent_thought_chunk",
                content: { type: "text", text: "partial" },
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
        });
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
      const u1Entry = { type: "message", id: "u1", parentId: null, message: { role: "user" } };
      branchEntries = [u1Entry];
      allEntries.push(u1Entry);
      const t1 = await streamSimple(
        testModel(),
        makeTranscript([{ role: "user", content: "turn-1", timestamp: 1 }]),
        { sessionId: "pi-tree" },
      ).result();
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
      assert.equal(persisted[2]?.lastMessageId, undefined);

      await runtime.invalidateConversation();
      assert.equal(forkCalls.length, 0);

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
      assert.deepEqual(forkCalls[0], { sessionId: "agy-new-1", messageId: "step-3" });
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
      assert.equal(forkCalls.length, 1);
      assert.equal(persisted[3]?.conversationId, "agy-fork-1");
      assert.equal(persisted[3]?.turns, 2);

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
      assert.equal(clientCreates, 1);
      assert.equal(newCalls.length, 2);
      assert.equal(prompts.at(-1)?.sessionId, "agy-new-2");
      assert.match(prompts.at(-1)?.text ?? "", /<conversation_history>/);
    } finally {
      await runtime.dispose();
    }

    // 2. Cross-session /fork mid-conversation passes messageId on Turn 1 and preserves lastMessageId.
    const parentSt1: AgyConversationState = {
      version: 1,
      kind: "conversation",
      toolMode: "native",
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
        .map((e) => JSON.stringify(e))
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
          checkBinary: stubCheckBinary,
          createClient: () =>
            createMockAcpClient({
              async initialize() {
                return {
                  protocolVersion: 1,
                  agentCapabilities: { sessionCapabilities: { fork: {} } },
                };
              },
              async newSession() {
                return { sessionId: "unexpected-new" };
              },
              async forkSession(opts) {
                seenForks.push({ sessionId: opts.sessionId, messageId: opts.messageId });
                return { sessionId: "agy-mid-forked-1" };
              },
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
            }),
        }),
    });
    ext(mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

    for (const h of handlers.get("session_start") ?? []) {
      await h({ type: "session_start", reason: "fork", previousSessionFile: parentFile }, mockCtx);
    }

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
    for (const h of handlers.get("agent_end") ?? []) await h({}, mockCtx);

    assert.deepEqual(seenForks, [{ sessionId: "agy-parent-1", messageId: "step-2" }]);
    assert.deepEqual(seenChildPrompts, [{ sessionId: "agy-mid-forked-1", text: "edited turn-2" }]);
    const forkedStateEntry = childBranch.at(-1) as { data?: AgyConversationState } | undefined;
    assert.deepEqual(forkedStateEntry?.data, {
      version: 1,
      kind: "conversation",
      toolMode: "native",
      sessionId: "pi-mid-fork-child",
      conversationId: "agy-mid-forked-1",
      cwd: "/work",
      turns: 2,
      lastMessageId: "step-5",
    });

    for (const h of handlers.get("session_shutdown") ?? []) {
      await h({ type: "session_shutdown" }, mockCtx);
    }
  } finally {
    fs.rmSync(agentsDir, { recursive: true, force: true });
    fs.rmSync(tmpSessionsDir, { recursive: true, force: true });
  }
});

test("isolated setup cancels a slow binary probe before spawning a worker", async (t) => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-probe-"));
  let spawned = false;
  const runtime = new AgyRuntime({
    cwd: agentsDir,
    agentsDir,
    checkBinary: async (_path, signal) => {
      await delay(200, undefined, { signal });
      return stubCheckBinary();
    },
    createClient: () => {
      spawned = true;
      return createMockAcpClient();
    },
  });
  t.after(async () => {
    await runtime.dispose();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  });
  await assert.rejects(
    runtime.startEphemeralTurn({ modelId: testModel().id, prompt: [], timeoutMs: 20 }),
    { name: "AgyFirstResponseTimeoutError" },
  );
  assert.equal(spawned, false);
});

test("leased isolated worker reuses sequentially across ephemeral and aux turns, overflows concurrently, expires by TTL, and cleans up on dispose", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-leased-pool-"));
  const createdClients: Array<{
    id: number;
    sessions: string[];
    closed: string[];
    disposed: boolean;
  }> = [];
  let seq = 0;
  let blockNextPrompt = false;
  let releaseBlockedPrompt: (() => void) | undefined;
  let onOpen: (() => void) | undefined;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    isolatedIdleTtlMs: 35,
    checkBinary: stubCheckBinary,
    createClient: () => {
      const rec = {
        id: createdClients.length + 1,
        sessions: [] as string[],
        closed: [] as string[],
        disposed: false,
      };
      createdClients.push(rec);
      return createMockAcpClient({
        async newSession() {
          seq += 1;
          const sid = `iso-${rec.id}-${seq}`;
          rec.sessions.push(sid);
          onOpen?.();
          return { sessionId: sid };
        },
        async resumeSession() {
          throw new Error("isolated worker must not resume");
        },
        cancelSession() {
          releaseBlockedPrompt?.();
        },
        async closeSession(sid) {
          rec.closed.push(sid);
        },
        async prompt(_sid, _blocks, opts) {
          if (blockNextPrompt) {
            blockNextPrompt = false;
            await new Promise<void>((resolve) => {
              releaseBlockedPrompt = resolve;
              opts?.signal?.addEventListener("abort", () => resolve(), { once: true });
            });
            if (opts?.signal?.aborted) return { stopReason: "cancelled" };
          }
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: `worker-${rec.id}` },
          });
          return { stopReason: "end_turn" };
        },
        onDispose() {
          rec.disposed = true;
        },
      });
    },
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-pool-main",
    getBranchEntries: () => [],
    getMainToolNames: () => ["read"],
    replayStore: new AgyReplayStore(),
  });

  try {
    await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "e1", timestamp: 1 }]),
      { sessionId: "eph-seq-1" },
    ).result();
    await streamSimple(
      testModel(),
      makeTranscript([
        {
          role: "system",
          content: "aux sys",
          toolsAdded: [{ name: "sub_tool", description: "sub", parameters: {} }],
          timestamp: 0,
        },
        { role: "user", content: "aux1", timestamp: 1 },
      ]),
      { sessionId: "aux-seq-1" },
    ).result();
    await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "e2", timestamp: 2 }]),
      { sessionId: "eph-seq-2" },
    ).result();

    assert.equal(createdClients.length, 1);
    assert.equal(createdClients[0]?.sessions.length, 3);
    assert.equal(createdClients[0]?.closed.length, 3);
    assert.equal(createdClients[0]?.disposed, false);

    blockNextPrompt = true;
    const busyHandle = await runtime.startEphemeralTurn({
      modelId: "gemini-4-hydrogen",
      prompt: [{ type: "text", text: "hold worker 1" }],
    });
    await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "overflow", timestamp: 3 }]),
      { sessionId: "eph-overflow" },
    ).result();
    assert.equal(createdClients.length, 2);
    releaseBlockedPrompt?.();
    await busyHandle.controller.drainWave(() => {});
    busyHandle.onConsumed?.();
    await new Promise((r) => setTimeout(r, 5));
    assert.equal(createdClients.filter((c) => !c.disposed).length, 1);

    await new Promise((r) => setTimeout(r, 80));
    assert.equal(
      createdClients.every((c) => c.disposed),
      true,
    );

    await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "e3", timestamp: 4 }]),
      { sessionId: "eph-seq-3" },
    ).result();
    assert.equal(createdClients.length, 3);

    blockNextPrompt = true;
    const pending = await runtime.startEphemeralTurn({
      modelId: "gemini-4-hydrogen",
      prompt: [{ type: "text", text: "still running at shutdown" }],
    });
    // Dispose between session/new and session/prompt while another worker is busy.
    let closing: Promise<void> | undefined;
    onOpen = () => {
      closing = runtime.dispose();
    };
    await assert.rejects(
      runtime.startOrContinueAuxiliaryTurn({
        modelId: "gemini-4-hydrogen",
        tools: [],
        messages: [],
        prompt: [{ type: "text", text: "must not start" }],
      }),
      { name: "AbortError" },
    );
    await closing;
    const wave = await pending.controller.drainWave(() => {});
    assert.equal(wave.wave === "settled" && wave.result.stopReason, "aborted");
  } finally {
    await runtime.dispose();
    assert.equal(
      createdClients.every((c) => c.disposed),
      true,
    );
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("native startup seeds from Pi history instead of inheriting Pi or untagged ACP tools", async () => {
  for (const toolMode of ["pi", undefined] as const) {
    let prompt = "";
    const runtime = new AgyRuntime({
      cwd: "/work",
      toolMode: "native",
      checkBinary: stubCheckBinary,
      createClient: () =>
        createMockAcpClient({
          sessionId: "fresh",
          async prompt(_id, blocks) {
            prompt = JSON.stringify(blocks);
            return { stopReason: "end_turn" };
          },
        }),
    });
    const stream = createAntigravityStreamSimple({
      getRuntime: () => runtime,
      getSessionId: () => "pi-main",
      getBranchEntries: () => [
        {
          type: "custom",
          customType: AGY_STATE_ENTRY_TYPE,
          data: {
            version: 1,
            kind: "conversation",
            toolMode,
            sessionId: "pi-main",
            cwd: "/work",
            conversationId: "old",
            turns: 1,
          },
        },
      ],
      replayStore: new AgyReplayStore(),
    });
    try {
      await stream(
        testModel(),
        makeTranscript([
          { role: "user", content: "earlier question", timestamp: 1 },
          { role: "assistant", content: [{ type: "text", text: "prior answer" }], timestamp: 2 },
          { role: "user", content: "next", timestamp: 3 },
        ]),
      ).result();
      assert.equal(runtime.conversationId, "fresh");
      assert.match(prompt, /prior answer/);
    } finally {
      await runtime.dispose();
    }
  }
});

test("Turn-1 forkSource attaches MCP and systemPromptAppend directly in one forkSession RPC without respawn or resumeSession", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-fork-direct-mcp-"));
  const bridge = await startTestBridge(
    "pi-fork-direct-mcp",
    [{ name: "read", description: "Read", parameters: {} }],
    "tok-fork-direct",
  );

  let spawnCount = 0;
  let resumeCount = 0;
  const forkCalls: Array<{ sessionId: string; mcpCount: number; systemPromptAppend?: string }> = [];
  const seenToolsAtPrompt: string[][] = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-fork-direct",
    toolMode: "pi",
    ensureBridge: async () => true,
    checkBinary: stubCheckBinary,
    createClient: () => {
      spawnCount += 1;
      return createMockAcpClient({
        async newSession() {
          throw new Error("should not call newSession when forkSource is present");
        },
        async forkSession(opts) {
          forkCalls.push({
            sessionId: opts.sessionId,
            mcpCount: opts.mcpServers?.length ?? 0,
            systemPromptAppend: opts.systemPromptAppend,
          });
          return { sessionId: "forked-conv-1" };
        },
        async resumeSession(opts) {
          resumeCount += 1;
          return { sessionId: opts.sessionId };
        },
        async prompt(_sid, _blocks, opts) {
          const res = await fetch(bridge.url!, {
            method: "POST",
            headers: { "content-type": "application/json", "x-pi-bridge-token": "tok-fork-direct" },
            body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }),
          });
          const json = (await res.json()) as { result: { tools: Array<{ name: string }> } };
          seenToolsAtPrompt.push(json.result.tools.map((t) => t.name));
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "fork-ok" },
          });
          return { stopReason: "end_turn" };
        },
      });
    },
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-fork-1",
    getBranchEntries: () => [],
    getPendingForkSource: () => ({
      toolMode: "pi",
      conversationId: "parent-conv",
      messageId: "msg-5",
      turns: 3,
    }),
    replayStore: new AgyReplayStore(),
  });

  try {
    await runtime.warmupClient();
    const t1 = await streamSimple(
      testModel(),
      makeTranscript([
        {
          role: "system",
          content: "",
          sections: { custom: "FORK_SYS_KEEP" },
          toolsAdded: [{ name: "codemode", description: "Final fork tools", parameters: {} }],
          timestamp: 0,
        },
        { role: "user", content: "continue fork", timestamp: 1 },
      ]),
      { sessionId: "pi-fork-1" },
    ).result();
    assert.equal(t1.stopReason, "stop");
    assert.equal(spawnCount, 1);
    assert.equal(resumeCount, 0);
    assert.equal(forkCalls.length, 1);
    assert.equal(forkCalls[0]?.sessionId, "parent-conv");
    assert.equal(forkCalls[0]?.mcpCount, 1);
    assert.match(forkCalls[0]?.systemPromptAppend ?? "", /FORK_SYS_KEEP/);
    assert.deepEqual(seenToolsAtPrompt[0], ["pi__codemode"]);

    await bridge.close();
    const failed = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "next", timestamp: 2 }]),
    ).result();
    assert.match(failed.errorMessage ?? "", /Pi tool bridge unavailable/);
    assert.equal(spawnCount, 1, "never start a native agent when the Pi bridge fails");
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});
