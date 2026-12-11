import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type antigravityExtension from "../index.ts";
import { createAntigravityExtension } from "../index.ts";
import { ACP_INVALID_PARAMS_CODE, type AcpHttpMcpServer } from "../src/acp/client.ts";
import { AgyPiBridge } from "../src/bridge/server.ts";
import { MAX_AGY_PROMPT_BYTES } from "../src/provider/prompt.ts";
import { AgyRuntime } from "../src/provider/runtime.ts";
import { AGY_STATE_ENTRY_TYPE, type AgyConversationState } from "../src/provider/state.ts";
import { createAntigravityStreamSimple } from "../src/provider/stream.ts";
import { AgyReplayStore } from "../src/provider/turn.ts";
import { makeTranscript, testModel } from "./runtime-test-helpers.ts";

test("compaction isolates summarization on ephemeral clients and resets main ACP session with seeded history", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-compact-agents-"));
  const persisted: AgyConversationState[] = [];
  const mainSessionPrompts: Array<{ sessionId: string; text: string }> = [];
  const ephemeralClients: Array<{
    agentName?: string;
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
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    onPersistedState: (s) => persisted.push(s),
    createClient: (opts) => {
      const isEphemeral = Boolean(opts.agentName);
      if (isEphemeral) {
        const record = {
          agentName: opts.agentName,
          mcpServerCounts: [] as number[],
          closedCount: 0,
          disposed: false,
          promptTexts: [] as string[],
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
            ephSeq += 1;
            record.mcpServerCounts.push(newOpts.mcpServers?.length ?? 0);
            return { sessionId: `eph-${ephSeq}` };
          },
          async resumeSession() {
            throw new Error("ephemeral client must not resume");
          },
          async setConfigOption() {
            return {};
          },
          cancelSession() {},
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
    assert.equal(ephemeralClients.length, 1);
    assert.deepEqual(ephemeralClients[0]?.mcpServerCounts, [0, 0]);
    assert.equal(ephemeralClients[0]?.closedCount, 2);
    assert.equal(ephemeralClients[0]?.disposed, false);
    assert.equal(ephemeralClients[0]?.promptTexts.length, 2);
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
    assert.equal(ephemeralClients[0]?.disposed, true);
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
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    onPersistedState: (s) => persisted.push(s),
    createClient: (opts) => {
      const isEphemeral = Boolean(opts.agentName);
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

test("large systemPromptAppend plus >200KB history stays within MAX_AGY_PROMPT_BYTES on main and ephemeral turns", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-budget-agents-"));
  const seenMainTexts: string[] = [];
  const seenEphemeralTexts: string[] = [];
  const mainSystemPromptAppends: string[] = [];
  const ephemeralSystemPromptAppends: string[] = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    getToolMode: () => "native",
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: (opts) => {
      const isEphemeral = Boolean(opts.agentName);
      let alive = true;
      return {
        get isAlive() {
          return alive;
        },
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession(newOpts) {
          if (newOpts.systemPromptAppend !== undefined) {
            if (isEphemeral) {
              ephemeralSystemPromptAppends.push(newOpts.systemPromptAppend);
            } else {
              mainSystemPromptAppends.push(newOpts.systemPromptAppend);
            }
          }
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
    const mainSys = mainSystemPromptAppends[0] ?? "";
    assert.ok(Buffer.byteLength(mainText, "utf8") <= MAX_AGY_PROMPT_BYTES);
    assert.match(mainSys, /^SYS_HEADER/);
    assert.match(mainSys, /SYS_FOOTER/);
    assert.match(mainText, /<\/conversation_history>/);
    assert.match(mainText, /RECENT_KEPT_TURN/);
    assert.match(mainText, /FINAL_COMPLETE_LIVE_PROMPT$/);

    const ephMsg = await streamSimple(testModel(), makeTranscript(largeMessages), {
      sessionId: "pi-budget-side",
    }).result();
    assert.equal(ephMsg.stopReason, "stop");
    assert.equal(seenEphemeralTexts.length, 1);
    const ephText = seenEphemeralTexts[0] ?? "";
    const ephSys = ephemeralSystemPromptAppends[0] ?? "";
    assert.ok(Buffer.byteLength(ephText, "utf8") <= MAX_AGY_PROMPT_BYTES);
    assert.match(ephSys, /SYS_HEADER/);
    assert.match(ephSys, /SYS_FOOTER/);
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
    checkBinary: async () => ({ binary: "/bin/agy", version: "1.5.28" }),
    createClient(opts) {
      let auxMcpServer: AcpHttpMcpServer | undefined;
      let isAux = false;
      return {
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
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
          if (isAux) {
            throw new Error("auxiliary client must never resume");
          }
          return { sessionId: "conv-main-1" };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async closeSession() {
          if (isAux) {
            auxClosed = true;
          }
        },
        async prompt(_sid, blocks, promptOpts) {
          if (!isAux) {
            const text = blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n");
            mainCalls.push(text);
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
        async dispose() {
          if (isAux) {
            auxDisposed = true;
          }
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
    assert.equal(auxDisposed, false);
    assert.equal(runtime.conversationId, "conv-main-1");
    assert.equal(mainCalls.length, 1);

    await new Promise((r) => setTimeout(r, 20));
    assert.deepEqual(
      fs.readdirSync(agentsDir).filter((name) => name.startsWith("pi-aux-")),
      [],
    );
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
    checkBinary: async () => ({ binary: "/bin/agy", version: "1.5.28" }),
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
  const launched: Array<{ agentName: string; mcpServerName: string; mcpCount: number }> = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    checkBinary: async () => ({ binary: "/bin/agy", version: "1.5.28" }),
    createClient(opts) {
      return {
        isAlive: true,
        async initialize() {
          return { protocolVersion: 1 };
        },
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

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    isolatedIdleTtlMs: 35,
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: () => {
      const rec = {
        id: createdClients.length + 1,
        sessions: [] as string[],
        closed: [] as string[],
        disposed: false,
      };
      createdClients.push(rec);
      let alive = true;
      return {
        get isAlive() {
          return alive;
        },
        async initialize() {
          return { protocolVersion: 1 };
        },
        async newSession() {
          seq += 1;
          const sid = `iso-${rec.id}-${seq}`;
          rec.sessions.push(sid);
          return { sessionId: sid };
        },
        async resumeSession() {
          throw new Error("isolated worker must not resume");
        },
        async setConfigOption() {
          return {};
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
            });
          }
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: `worker-${rec.id}` },
          });
          return { stopReason: "end_turn" };
        },
        async dispose() {
          alive = false;
          rec.disposed = true;
        },
      };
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
    // Sequential ephemeral -> aux -> ephemeral reuses 1 worker client.
    await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "e1", timestamp: 1 }]),
      {
        sessionId: "eph-seq-1",
      },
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
      {
        sessionId: "eph-seq-2",
      },
    ).result();

    assert.equal(createdClients.length, 1);
    assert.equal(createdClients[0]?.sessions.length, 3);
    assert.equal(createdClients[0]?.closed.length, 3);
    assert.equal(createdClients[0]?.disposed, false);

    // Concurrent overflow while Worker 1 is busy spawns Worker 2, and leaves only 1 idle parked afterward.
    blockNextPrompt = true;
    const busyHandle = await runtime.startEphemeralTurn({
      modelId: "gemini-4-hydrogen",
      prompt: [{ type: "text", text: "hold worker 1" }],
    });
    await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "overflow", timestamp: 3 }]),
      {
        sessionId: "eph-overflow",
      },
    ).result();
    assert.equal(createdClients.length, 2);
    releaseBlockedPrompt?.();
    await busyHandle.controller.drainWave(() => {});
    busyHandle.onConsumed?.();
    // Yield a microtask so Worker 1's onFinally finishes releasing.
    await new Promise((r) => setTimeout(r, 5));
    const aliveCountAfterConcurrent = createdClients.filter((c) => !c.disposed).length;
    assert.equal(aliveCountAfterConcurrent, 1);

    // Idle TTL expiry disposes the remaining parked worker.
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(
      createdClients.every((c) => c.disposed),
      true,
    );

    // Next turn parks a fresh worker, which runtime.dispose() disposes along with static pi-tools file.
    await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "e3", timestamp: 4 }]),
      {
        sessionId: "eph-seq-3",
      },
    ).result();
    assert.equal(createdClients.length, 3);
    assert.equal(createdClients[2]?.disposed, false);
  } finally {
    await runtime.dispose();
    assert.equal(
      createdClients.every((c) => c.disposed),
      true,
    );
    assert.deepEqual(
      fs.readdirSync(agentsDir).filter((name) => name.startsWith("pi-tools-")),
      [],
    );
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("/fork warmup attaches fork with mcpServers=[] and Turn 1 attaches late MCP catalog via warm resumeSession without respawn", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-fork-late-mcp-"));
  const bridge = new AgyPiBridge("pi-fork-late-mcp");
  bridge.setToolSource(() => [{ name: "read", description: "Read", parameters: {} }]);
  bridge.refreshTools();
  await bridge.start();

  let spawnCount = 0;
  const forkCalls: Array<{ sessionId: string; mcpCount: number }> = [];
  const resumeCalls: Array<{
    sessionId: string;
    mcpCount: number;
    systemPromptAppend?: string;
  }> = [];
  const seenToolsAtPrompt: string[][] = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-fork-late",
    getToolMode: () => "pi",
    ensureBridge: async () => true,
    checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
    createClient: () => {
      spawnCount += 1;
      let alive = true;
      return {
        get isAlive() {
          return alive;
        },
        async initialize() {
          return { protocolVersion: 1 };
        },
        async listSessions() {
          return { sessions: [] };
        },
        async newSession() {
          throw new Error("should not call newSession after fork warmup");
        },
        async forkSession(opts) {
          forkCalls.push({ sessionId: opts.sessionId, mcpCount: opts.mcpServers?.length ?? 0 });
          return { sessionId: "forked-conv-1" };
        },
        async resumeSession(opts) {
          resumeCalls.push({
            sessionId: opts.sessionId,
            mcpCount: opts.mcpServers?.length ?? 0,
            systemPromptAppend: opts.systemPromptAppend,
          });
          return { sessionId: opts.sessionId };
        },
        async setConfigOption() {
          return {};
        },
        cancelSession() {},
        async prompt(_sid, _blocks, opts) {
          const res = await fetch(bridge.url!, {
            method: "POST",
            headers: { "content-type": "application/json", "x-pi-bridge-token": "tok-fork-late" },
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
        async dispose() {
          alive = false;
        },
      };
    },
  });

  const persistedForkStates: AgyConversationState[] = [];
  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-fork-1",
    getBranchEntries: () =>
      persistedForkStates.map((s) => ({
        type: "custom",
        customType: AGY_STATE_ENTRY_TYPE,
        data: s,
      })) as never,
    replayStore: new AgyReplayStore(),
  });

  try {
    await runtime.warmupClient({
      fork: {
        piSessionId: "pi-fork-1",
        source: { conversationId: "parent-conv", messageId: "msg-5", turns: 3 },
        onForked: (s) => persistedForkStates.push(s),
      },
    });
    assert.equal(spawnCount, 1);
    assert.deepEqual(forkCalls, [{ sessionId: "parent-conv", mcpCount: 0 }]);
    assert.equal(runtime.conversationId, "forked-conv-1");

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
    assert.equal(spawnCount, 1, "Turn 1 after fork warmup must attach MCP via warm resumeSession");
    assert.equal(resumeCalls.length, 1);
    assert.equal(resumeCalls[0]?.sessionId, "forked-conv-1");
    assert.equal(resumeCalls[0]?.mcpCount, 1);
    assert.match(resumeCalls[0]?.systemPromptAppend ?? "", /FORK_SYS_KEEP/);
    assert.deepEqual(seenToolsAtPrompt[0], ["pi__codemode"]);
  } finally {
    await runtime.dispose();
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});
