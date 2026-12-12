import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import antigravityExtension, { createAntigravityExtension } from "../index.ts";
import type { AgyPiBridge } from "../src/bridge/server.ts";
import { AgyRuntime } from "../src/provider/runtime.ts";
import { AGY_STATE_ENTRY_TYPE, type AgyConversationState } from "../src/provider/state.ts";
import type { createAntigravityStreamSimple } from "../src/provider/stream.ts";
import {
  callBridgeTool,
  createMockAcpClient,
  makeTranscript,
  stubCheckBinary,
  testModel,
} from "./runtime-test-helpers.ts";

const STALE_EXTENSION_CTX_ERROR =
  "This extension ctx is stale after session replacement or reload. Do not use a captured pi or command ctx after ctx.newSession(), ctx.fork(), ctx.switchSession(), or ctx.reload().";

function createMockPiExtension(options?: {
  flags?: Record<string, unknown>;
  activeTools?: string[];
  allTools?: Array<{ name: string; description: string; parameters: unknown; exposure?: string }>;
  sessionId?: string;
  cwd?: string;
  hasUI?: boolean;
  model?: { provider: string; id: string; input?: string[] };
  branchEntries?: unknown[];
}) {
  const flagValues = new Map<string, unknown>(Object.entries(options?.flags ?? {}));
  const handlers = new Map<
    string,
    Array<(event: unknown, ctx: unknown) => Promise<unknown> | unknown>
  >();
  const commands = new Map<string, { handler: (args: string, ctx: unknown) => Promise<void> }>();
  const branchEntries = [...(options?.branchEntries ?? [])];
  let activeTools = [...(options?.activeTools ?? ["read", "bash"])];
  let invalidated = false;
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
  let providerConfig:
    | {
        models?: Array<{
          id: string;
          thinkingLevelMap?: Record<string, string | null | undefined>;
        }>;
        refreshModels?: (context: {
          allowNetwork: boolean;
          force: boolean;
          signal: AbortSignal;
        }) => Promise<Array<{ id: string }>>;
        streamSimple: ReturnType<typeof createAntigravityStreamSimple>;
      }
    | undefined;

  const assertNotStale = () => {
    if (invalidated) throw new Error(STALE_EXTENSION_CTX_ERROR);
  };

  const statuses: Array<string | undefined> = [];
  const workingMessages: Array<string | undefined> = [];
  const notifications: Array<{ message: string; level?: string }> = [];

  const allTools = options?.allTools ?? [
    { name: "read", description: "Read", parameters: {} },
    { name: "bash", description: "Bash", parameters: {} },
    { name: "antigravity", description: "", parameters: {}, exposure: "model-only" },
  ];

  const mockPi = {
    registerFlag() {},
    getFlag: (name: string) => flagValues.get(name),
    getAllTools() {
      assertNotStale();
      return allTools;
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
    registerProvider(_id: string, config: typeof providerConfig) {
      providerConfig = config;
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
    appendEntry(customType: string, data: unknown) {
      assertNotStale();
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
    isIdle: () => true,
    get hasUI() {
      assertNotStale();
      return options?.hasUI ?? true;
    },
    get cwd() {
      assertNotStale();
      return options?.cwd ?? "/work";
    },
    get model() {
      assertNotStale();
      return (
        options?.model ?? {
          provider: "antigravity",
          id: "gemini-4-hydrogen",
          input: ["text", "image"],
        }
      );
    },
    get sessionManager() {
      assertNotStale();
      return {
        getSessionId: () => options?.sessionId ?? "pi-ext-test",
        getBranch: () => branchEntries,
        getEntries: () => branchEntries,
      };
    },
    get ui() {
      assertNotStale();
      return {
        theme: { fg: (_level: string, text: string) => text },
        select: async () => undefined,
        setStatus: (_id: string, text: string | undefined) => {
          assertNotStale();
          statuses.push(text);
        },
        setWorkingMessage: (message: string | undefined) => {
          assertNotStale();
          workingMessages.push(message);
        },
        notify: (message: string, level?: string) => {
          assertNotStale();
          notifications.push({ message, level });
        },
      };
    },
  };

  const emit = async (event: string, payload: unknown, ctx: unknown = mockCtx) => {
    let last: unknown;
    for (const handler of handlers.get(event) ?? []) {
      last = await handler(payload, ctx);
    }
    return last;
  };

  return {
    mockPi,
    mockCtx,
    flagValues,
    commands,
    branchEntries,
    statuses,
    workingMessages,
    notifications,
    emit,
    setInvalidated: (next: boolean) => {
      invalidated = next;
    },
    getActiveTools: () => [...activeTools],
    setActiveTools: (next: string[]) => {
      activeTools = [...next];
    },
    getRegisteredTool: () => registeredTool,
    getProviderConfig: () => providerConfig,
    getStreamSimple: () => providerConfig?.streamSimple,
    getHandlers: (event: string) => handlers.get(event) ?? [],
  };
}

test("antigravityExtension defers CLI flag reads and adheres to Pi 1.9.0 wrapper/lifecycle hooks", async () => {
  const h = createMockPiExtension({ sessionId: "pi-flag-test" });
  antigravityExtension(h.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

  const models = h.getProviderConfig()?.models;
  assert.ok(models);
  const regById = new Map(models.map((m) => [m.id, m]));
  assert.equal(regById.get("gemini-4-neon")?.thinkingLevelMap?.xhigh, "xhigh");
  assert.equal(regById.get("gemini-4-hydrogen")?.thinkingLevelMap?.xhigh, "xhigh");
  assert.equal(regById.get("gemini-4-carbon")?.thinkingLevelMap?.xhigh, undefined);

  const tool = h.getRegisteredTool();
  assert.ok(tool);
  assert.equal(tool.exposure, "model-only");
  assert.equal(tool.defaultActive, false);
  assert.ok(h.getHandlers("agent_settled").length >= 1);
  assert.equal(
    (await tool.execute("missing-id", { tool: "Read a", input: {} })).terminate,
    undefined,
  );

  // Pi populates CLI flag values after extension factory execution.
  h.flagValues.set("agy-tools", "agy");
  h.flagValues.set("agy-plan", true);

  try {
    await h.emit(
      "session_start",
      {},
      { ...h.mockCtx, hasUI: false, model: { provider: "other", id: "m" } },
    );
    assert.equal(h.getActiveTools().includes("antigravity"), false);

    await h.commands.get("agy-doctor")?.handler("", h.mockCtx);
    const doctorReport = h.notifications[0]?.message ?? "";
    assert.match(doctorReport, /- Tool mode: acp:agy/);
    assert.match(doctorReport, /- Execution mode: plan/);

    await h.commands.get("agy-tools")?.handler("", h.mockCtx);
    assert.match(h.notifications.at(-1)?.message ?? "", /acp:agy/);

    h.setActiveTools(["read", "bash"]);
    await h.emit("session_tree", {});
    assert.equal(h.getActiveTools().includes("antigravity"), true);

    await h.emit(
      "before_agent_start",
      { systemPromptOptions: { skills: [] } },
      { ...h.mockCtx, model: { provider: "virtual-router", id: "auto" } },
    );

    await h.emit("model_select", {}, { ...h.mockCtx, model: { provider: "other", id: "m" } });
    assert.equal(h.statuses.at(-1), undefined);
    assert.equal(h.getActiveTools().includes("antigravity"), false);
  } finally {
    await h.emit("session_shutdown", {});
  }
});

test("tool choice is local to an idle, message-free session, including after tree rewind", async () => {
  const h = usageHarness(async () => ({ groups: [] }));
  const command = h.commands.get("agy-tools")!;
  await h.emit("session_start", { reason: "startup" });
  await command.handler("pi", { ...h.mockCtx, isIdle: () => false });
  assert.equal(h.notifications.at(-1)?.level, "warning");
  await command.handler("pi", h.mockCtx);
  assert.match(h.statuses.at(-1) ?? "", /acp:pi/);
  h.branchEntries.push({ type: "message", message: { role: "user" } });
  await command.handler("agy", {
    ...h.mockCtx,
    sessionManager: { ...h.mockCtx.sessionManager, getBranch: () => [] },
  });
  assert.match(h.notifications.at(-1)?.message ?? "", /locked/);
  await command.handler("", h.mockCtx);
  assert.match(h.notifications.at(-1)?.message ?? "", /acp:pi/);
  await h.emit("session_shutdown", {});
  h.branchEntries.length = 0;
  await h.emit("session_start", { reason: "new" });
  assert.match(h.statuses.at(-1) ?? "", /acp:agy/);
  await h.emit("session_shutdown", {});
});

test("busy sessions reject /agy-reset", async () => {
  const h = createMockPiExtension({ flags: { "agy-tools": "pi" } });
  antigravityExtension(h.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);
  const busy = { ...h.mockCtx, isIdle: () => false };
  await h.commands.get("agy-reset")?.handler("", busy);
  assert.equal(h.notifications.at(-1)?.level, "warning");
  assert.equal(h.branchEntries.length, 0);
});

function usageHarness(fetchUsage: typeof import("../src/acp/usage.ts").fetchAgyUsage) {
  const h = createMockPiExtension({ flags: { "agy-tools": "agy" } });
  createAntigravityExtension({
    fetchUsage,
    createRuntime: () =>
      ({
        warmupClient: async () => {},
        dispose: async () => {},
      }) as unknown as AgyRuntime,
  })(h.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);
  return h;
}

test("a new session refreshes immediately and ignores late usage from the previous session", async () => {
  const requests: Array<{ signal?: AbortSignal; finish: (percent: number) => void }> = [];
  const h = usageHarness(
    (opts) =>
      new Promise((resolve) => {
        requests.push({
          signal: opts?.signal,
          finish: (percent) =>
            resolve({
              groups: [
                {
                  name: "Gemini",
                  buckets: [
                    { id: "1", name: "quota", window: "5h", remainingFraction: percent / 100 },
                  ],
                },
              ],
            }),
        });
      }),
  );
  await h.emit("session_start", {});
  await h.emit("session_shutdown", {});
  assert.ok(requests[0].signal?.aborted);
  await h.emit("session_start", {});
  assert.equal(requests.length, 2);
  requests[1].finish(75);
  requests[0].finish(12);
  await Promise.resolve();
  await h.emit("model_select", {});
  assert.match(h.statuses.at(-1) ?? "", /75%/);
  await h.emit("session_shutdown", {});
});

test("manual usage refresh supersedes background work", async () => {
  let finish!: () => void;
  let calls = 0;
  const h = usageHarness(() => {
    if (++calls === 1)
      return new Promise((resolve) => {
        finish = () => resolve({ groups: [] });
      });
    return Promise.resolve({ groups: [] });
  });
  await h.emit("session_start", {});
  await h.commands.get("agy-usage")?.handler("", h.mockCtx);
  assert.equal(calls, 2);
  const before = h.statuses.length;
  finish();
  await h.emit("agent_settled", {});
  assert.equal(h.statuses.length, before);
  await h.emit("session_shutdown", {});
});

test("usage completion ignores a stale context even before shutdown", async () => {
  let finish!: () => void;
  const h = usageHarness(
    () =>
      new Promise((resolve) => {
        finish = () => resolve({ groups: [] });
      }),
  );
  await h.emit("session_start", {});
  const before = h.statuses.length;
  h.setInvalidated(true);
  finish();
  await h.emit("agent_settled", {});
  assert.equal(h.statuses.length, before);
  await h.emit("session_shutdown", {});
});

test("usage failures back off; /agy-usage retries immediately and caches success", async () => {
  let calls = 0;
  const h = usageHarness(async () => {
    if (++calls === 1) throw new Error("Please sign in to view account usage.");
    return { groups: [] };
  });
  await h.emit("session_start", {});
  await h.emit("agent_settled", {});
  assert.equal(calls, 1);
  await h.commands.get("agy-usage")?.handler("", h.mockCtx);
  await h.emit("agent_settled", {});
  assert.equal(calls, 2);
  assert.deepEqual(h.notifications, []);
  await h.emit("session_shutdown", {});
});

test("background warmup cancels on shutdown and session_shutdown awaits in-flight model_select dispose", async () => {
  const unhandled: unknown[] = [];
  const onUnhandled = (reason: unknown) => unhandled.push(reason);
  process.on("unhandledRejection", onUnhandled);

  try {
    const h = createMockPiExtension({ flags: { "agy-tools": "pi" } });
    let bridge: AgyPiBridge | undefined;
    let warmupCount = 0;
    let resolveDispose!: () => void;
    let disposeFinished = false;
    let blockDispose = false;
    let runtimeCreated = false;

    const ext = createAntigravityExtension({
      fetchUsage: async () => ({ groups: [] }),
      createRuntime: (deps) => {
        runtimeCreated = true;
        bridge = deps.bridge;
        return {
          warmupClient: async () => {
            warmupCount += 1;
            await deps.ensureBridge?.();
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

    ext(h.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

    await Promise.all([h.emit("session_start", {}), h.emit("session_shutdown", {})]);
    assert.equal(warmupCount, 0);
    assert.equal(runtimeCreated, false);

    h.setInvalidated(false);
    await h.emit("session_start", {});
    await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(warmupCount, 1);
    assert.equal(runtimeCreated, true);
    assert.equal(bridge?.running, true);
    const other = { ...h.mockCtx, model: { provider: "other", id: "other-model" } };
    await h.emit("model_select", {}, other);
    await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(bridge?.running, false);

    await h.emit("model_select", {});
    await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(bridge?.running, true);
    disposeFinished = false;
    blockDispose = true;
    await h.emit("model_select", {}, other);
    assert.equal(bridge?.running, true);

    const beforeShutdown = h.workingMessages.length;
    let shutdownResolved = false;
    const shutdownPromise = h.emit("session_shutdown", {}).then(() => {
      shutdownResolved = true;
    });
    h.setInvalidated(true);
    await Promise.resolve();
    assert.equal(shutdownResolved, false);
    assert.equal(disposeFinished, false);

    resolveDispose();
    await shutdownPromise;
    assert.equal(shutdownResolved, true);
    assert.equal(bridge?.running, false);
    assert.equal(disposeFinished, true);
    assert.equal(h.workingMessages.length, beforeShutdown);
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
    const h = createMockPiExtension();
    // A timestamp without usable cached models must not suppress discovery.
    const settings = path.join(agentDir, "antigravity.json");
    fs.writeFileSync(settings, JSON.stringify({ modelsFetchedAt: Date.now() }));
    const probeCalls: Array<{ timeoutMs?: number }> = [];
    let mode: "throw" | "empty" | "cancel" = "throw";
    const controller = new AbortController();

    const ext = createAntigravityExtension({
      probeModels: async (opts) => {
        probeCalls.push({ timeoutMs: opts?.timeoutMs });
        if (mode === "throw") throw new Error("agy models failed");
        if (mode === "cancel") {
          controller.abort();
          return [testModel()];
        }
        return [];
      },
    });
    ext(h.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

    const refreshModels = h.getProviderConfig()?.refreshModels;
    assert.ok(refreshModels);

    const bgResult = await refreshModels({
      allowNetwork: true,
      force: false,
      signal: controller.signal,
    });
    assert.ok(bgResult.length > 0);
    assert.deepEqual(probeCalls, [{ timeoutMs: 5_000 }]);

    probeCalls.length = 0;
    await assert.rejects(
      () => refreshModels({ allowNetwork: true, force: true, signal: controller.signal }),
      /agy models failed/,
    );
    assert.deepEqual(probeCalls, [{ timeoutMs: undefined }]);

    mode = "empty";
    probeCalls.length = 0;
    await assert.rejects(
      () => refreshModels({ allowNetwork: true, force: true, signal: controller.signal }),
      /returned no models/,
    );
    assert.deepEqual(probeCalls, [{ timeoutMs: undefined }]);

    mode = "cancel";
    const cancelled = await refreshModels({
      allowNetwork: true,
      force: true,
      signal: controller.signal,
    });
    assert.deepEqual(cancelled, bgResult);
    assert.equal(JSON.parse(fs.readFileSync(settings, "utf8")).cachedModels, undefined);
  } finally {
    if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
    fs.rmSync(agentDir, { recursive: true, force: true });
  }
});

test("session_start(reason: fork) runs Turn-1 ACP session/fork for /clone and /tree+/clone, falling back safely", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-fork-ext-"));
  const tmpSessionsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-fork-jsonl-"));

  const parentState: AgyConversationState = {
    version: 1,
    kind: "conversation",
    toolMode: "native",
    sessionId: "pi-parent",
    conversationId: "agy-parent-1",
    cwd: "/work",
    turns: 2,
    lastMessageId: "step-4",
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
  const noMessageIdEntries = [
    ...parentEntries.slice(0, 2),
    {
      type: "custom",
      id: "m1",
      parentId: "a1",
      customType: AGY_STATE_ENTRY_TYPE,
      data: {
        version: 1,
        kind: "conversation",
        toolMode: "native",
        sessionId: "pi-parent",
        conversationId: "agy-parent-1",
        cwd: "/work",
        turns: 2,
      },
    },
  ];
  const noMessageIdParentFile = path.join(tmpSessionsDir, "no-msgid-parent.jsonl");
  fs.writeFileSync(
    noMessageIdParentFile,
    [{ type: "session", version: 3, id: "pi-parent", cwd: "/work" }, ...noMessageIdEntries]
      .map((entry) => JSON.stringify(entry))
      .join("\n"),
  );

  const forkTranscript = [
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
  ];

  try {
    // 1. Direct /clone and /tree+/clone: warmup uses listSessions only; Turn 1 runs forkSession once without seeding.
    for (const variant of ["direct-clone", "tree-plus-clone"] as const) {
      const calls: string[] = [];
      const prompts: Array<{ sessionId: string; text: string }> = [];
      const h = createMockPiExtension({
        flags: { "agy-tools": "agy" },
        sessionId: `pi-${variant}`,
        branchEntries: variant === "tree-plus-clone" ? parentEntries.slice(0, 2) : parentEntries,
      });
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
                  calls.push("init");
                  return {
                    protocolVersion: 1,
                    agentCapabilities: { sessionCapabilities: { fork: {} } },
                  };
                },
                async listSessions() {
                  calls.push("list");
                  return { sessions: [] };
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
                  calls.push(`fork:${opts.sessionId}:${opts.messageId}`);
                  return { sessionId: "agy-forked-1" };
                },
                async prompt(sid, blocks, opts) {
                  prompts.push({
                    sessionId: sid,
                    text: blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n"),
                  });
                  opts?.onUpdate?.({
                    sessionUpdate: "agent_message_chunk",
                    content: { type: "text", text: "fork-ok" },
                  });
                  return { stopReason: "end_turn" };
                },
              }),
          }),
      });
      ext(h.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

      await h.emit("session_start", {
        type: "session_start",
        reason: "fork",
        previousSessionFile: cleanParentFile,
      });
      await new Promise((r) => setTimeout(r, 20));
      assert.deepEqual(calls, ["init", "list"]);

      const res = await h.getStreamSimple()!(testModel(), makeTranscript(forkTranscript), {
        sessionId: `pi-${variant}`,
      }).result();
      assert.equal(res.stopReason, "stop");
      await h.emit("agent_end", {});
      assert.deepEqual(calls, ["init", "list", "fork:agy-parent-1:step-4"]);
      assert.deepEqual(prompts, [{ sessionId: "agy-forked-1", text: "follow-up on clone" }]);
      const marker = h.branchEntries.at(-1) as { data?: AgyConversationState };
      assert.equal(marker?.data?.conversationId, "agy-forked-1");
      assert.equal(marker?.data?.turns, 3);
      await h.emit("session_shutdown", {});
    }

    // 2. Fork RPC failure (-32002) and markers lacking lastMessageId both fall back cleanly to seeded newSession.
    for (const variant of ["fork-error", "missing-message-id"] as const) {
      let forkCount = 0;
      const prompts: Array<{ sessionId: string; text: string }> = [];
      const h = createMockPiExtension({
        flags: { "agy-tools": "agy" },
        sessionId: `pi-${variant}`,
        branchEntries: variant === "missing-message-id" ? noMessageIdEntries : parentEntries,
      });
      const ext = createAntigravityExtension({
        fetchUsage: async () => ({ groups: [] }),
        createRuntime: (deps) =>
          new AgyRuntime({
            ...deps,
            agentsDir,
            checkBinary: stubCheckBinary,
            createClient: () =>
              createMockAcpClient({
                sessionId: `agy-seeded-${variant}`,
                async forkSession() {
                  forkCount += 1;
                  throw Object.assign(new Error("Session not found (code -32002)"), {
                    code: -32002,
                  });
                },
                async prompt(sid, blocks, opts) {
                  prompts.push({
                    sessionId: sid,
                    text: blocks.map((b) => (b.type === "text" ? b.text : "")).join("\n"),
                  });
                  opts?.onUpdate?.({
                    sessionUpdate: "agent_message_chunk",
                    content: { type: "text", text: "fallback-ok" },
                  });
                  return { stopReason: "end_turn" };
                },
              }),
          }),
      });
      ext(h.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

      await h.emit("session_start", {
        type: "session_start",
        reason: "fork",
        previousSessionFile:
          variant === "missing-message-id" ? noMessageIdParentFile : cleanParentFile,
      });
      const res = await h.getStreamSimple()!(testModel(), makeTranscript(forkTranscript), {
        sessionId: `pi-${variant}`,
      }).result();
      assert.equal(res.stopReason, "stop");
      assert.equal(forkCount, variant === "fork-error" ? 1 : 0);
      assert.equal(prompts[0]?.sessionId, `agy-seeded-${variant}`);
      assert.match(prompts[0]?.text ?? "", /<conversation_history>/);
      assert.match(prompts[0]?.text ?? "", /follow-up on clone$/);
      await h.emit("session_shutdown", {});
    }
  } finally {
    fs.rmSync(agentsDir, { recursive: true, force: true });
    fs.rmSync(tmpSessionsDir, { recursive: true, force: true });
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

  const h = createMockPiExtension({
    cwd: tmpDir,
    sessionId: "pi-ext-toolres",
    allTools: [
      { name: "read", description: "read file", parameters: {} },
      { name: "bash", description: "bash", parameters: {} },
    ],
  });
  let capturedBridge: AgyPiBridge | undefined;
  const seenPrompts: Array<ReadonlyArray<{ type: string; text?: string; resource?: unknown }>> = [];
  let releasePrompt1: (() => void) | undefined;

  const ext = createAntigravityExtension({
    fetchUsage: async () => ({ groups: [] }),
    createRuntime: (deps) => {
      capturedBridge = deps.bridge;
      return new AgyRuntime({
        ...deps,
        agentsDir,
        checkBinary: stubCheckBinary,
        createClient: () =>
          createMockAcpClient({
            sessionId: "ext-media-sess",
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
                await callBridgeTool(
                  capturedBridge!,
                  "pi__read",
                  { path: "guide.pdf" },
                  { token: deps.bridgeToken ?? "" },
                );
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
          }),
      });
    },
  });

  ext(h.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

  try {
    h.flagValues.set("agy-tools", "pi");
    await h.emit("before_agent_start", { systemPromptOptions: { skills: [] } });
    const streamSimple = h.getStreamSimple()!;
    const model = testModel();
    let messages: unknown[] = [{ role: "user", content: "read guide.pdf", timestamp: 1 }];
    const msg1 = await streamSimple(model, makeTranscript(messages), {
      sessionId: "pi-ext-toolres",
    }).result();
    const call = msg1.content.find((b) => b.type === "toolCall");
    assert.ok(call && call.type === "toolCall");
    const capturedToolCallId = call.id;

    const excludedPayloads = [
      [
        {
          toolCallId: "not-pending",
          toolName: "read",
          input: { path: "guide.pdf" },
          content: [{ type: "text", text: "%PDF-1.4..." }],
          isError: false,
        },
      ],
      [
        {
          toolCallId: capturedToolCallId,
          toolName: "read",
          input: { path: "guide.pdf", offset: 1, limit: 10 },
          content: [{ type: "text", text: "%PDF-1.4..." }],
          isError: false,
        },
      ],
      [
        {
          toolCallId: capturedToolCallId,
          toolName: "read",
          parentToolCallId: "codemode-parent-1",
          input: { path: "guide.pdf" },
          content: [{ type: "text", text: "%PDF-1.4..." }],
          isError: false,
        },
      ],
      [
        {
          toolCallId: capturedToolCallId,
          toolName: "read",
          input: { path: "guide.pdf" },
          content: [{ type: "text", text: "error" }],
          isError: true,
        },
      ],
      [
        {
          toolCallId: capturedToolCallId,
          toolName: "read",
          input: { path: "guide.pdf" },
          content: [{ type: "image", data: "aW1n", mimeType: "image/png" }],
          isError: false,
        },
      ],
      [
        {
          toolCallId: capturedToolCallId,
          toolName: "read",
          input: { path: "guide.pdf" },
          content: [{ type: "text", text: "%PDF-1.4..." }],
          isError: false,
        },
        { ...h.mockCtx, model: { provider: "openai", id: "gpt-4o", input: ["text", "image"] } },
      ],
    ] as const;
    for (const [ev, ctx] of excludedPayloads) {
      assert.equal(await h.emit("tool_result", ev, ctx), undefined);
    }

    const hugeRes = (await h.emit("tool_result", {
      toolCallId: capturedToolCallId,
      toolName: "read",
      input: { path: "huge.pdf" },
      content: [{ type: "text", text: "%PDF-1.4..." }],
      details: { truncation: { truncated: true } },
      isError: false,
    })) as { content?: Array<{ type: string; text?: string }>; details?: unknown };
    assert.deepEqual(hugeRes?.details, {});
    assert.match(hugeRes?.content?.[0]?.text ?? "", /exceeds Antigravity ACP 20 MB/);

    const replaced = (await h.emit("tool_result", {
      toolCallId: capturedToolCallId,
      toolName: "read",
      input: { path: "guide.pdf" },
      content: [{ type: "text", text: "%PDF-1.4 raw binary dump..." }],
      details: { truncation: { truncated: true } },
      isError: false,
    })) as { content?: Array<{ type: string; text?: string }>; details?: unknown };
    assert.deepEqual(replaced?.details, {});
    assert.match(replaced?.content?.[0]?.text ?? "", /^Read PDF file \[application\/pdf\] \(/);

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
    await h.emit("session_shutdown", {});
    fs.rmSync(tmpDir, { recursive: true, force: true });
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("createAntigravityExtension tool_call hook pre-flight blocks >20MB bridged read media before read execution", async () => {
  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-toolcall-work-"));
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-toolcall-agents-"));
  const hugePdfPath = path.join(workDir, "huge.pdf");
  const smallPdfPath = path.join(workDir, "small.pdf");
  const fdHuge = fs.openSync(hugePdfPath, "w");
  fs.writeSync(fdHuge, "%PDF-1.7\n");
  fs.ftruncateSync(fdHuge, 21 * 1024 * 1024);
  fs.closeSync(fdHuge);
  fs.writeFileSync(smallPdfPath, "%PDF-1.4\nhello");

  const h = createMockPiExtension({
    hasUI: false,
    cwd: workDir,
    sessionId: "pi-preflight",
    activeTools: ["read"],
    allTools: [{ name: "read", description: "Read", parameters: {} }],
  });
  let capturedBridge: AgyPiBridge | undefined;
  let releasePrompt1: (() => void) | undefined;

  const ext = createAntigravityExtension({
    fetchUsage: async () => ({ groups: [] }),
    createRuntime: (deps) => {
      capturedBridge = deps.bridge;
      return new AgyRuntime({
        ...deps,
        agentsDir,
        checkBinary: stubCheckBinary,
        createClient: () =>
          createMockAcpClient({
            sessionId: "preflight-sess",
            cancelSession() {
              releasePrompt1?.();
            },
            async prompt(_sid, _blocks, opts) {
              opts?.onUpdate?.({
                sessionUpdate: "tool_call",
                toolCallId: "tc-pf-1",
                name: "pi__read",
                title: "pi__read",
                status: "in_progress",
              });
              await callBridgeTool(
                capturedBridge!,
                "pi__read",
                { path: "huge.pdf" },
                { token: deps.bridgeToken ?? "" },
              );
              await new Promise<void>((resolve) => {
                releasePrompt1 = resolve;
              });
              return { stopReason: "cancelled" };
            },
          }),
      });
    },
  });

  ext(h.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

  try {
    h.flagValues.set("agy-tools", "pi");
    await h.emit("before_agent_start", { systemPromptOptions: { skills: [] } });
    const msg1 = await h.getStreamSimple()!(
      testModel(),
      makeTranscript([{ role: "user", content: "read huge.pdf", timestamp: 1 }]),
      { sessionId: "pi-preflight" },
    ).result();
    const call = msg1.content.find((b) => b.type === "toolCall");
    assert.ok(call && call.type === "toolCall");

    const blocked = (await h.emit("tool_call", {
      toolCallId: call.id,
      toolName: "read",
      input: { path: "huge.pdf" },
    })) as { block?: boolean; reason?: string } | undefined;
    assert.equal(blocked?.block, true);
    assert.match(blocked?.reason ?? "", /exceeds inline|21\.0 MB/);

    assert.equal(
      await h.emit("tool_call", {
        toolCallId: call.id,
        toolName: "read",
        input: { path: "small.pdf" },
      }),
      undefined,
    );
    assert.equal(
      await h.emit("tool_call", {
        toolCallId: "not-pending",
        toolName: "read",
        input: { path: "huge.pdf" },
      }),
      undefined,
    );
  } finally {
    await h.emit("session_shutdown", {});
    fs.rmSync(workDir, { recursive: true, force: true });
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("createAntigravityExtension dynamically gates native wrapper replay on active tools", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-subagent-gate-"));
  const h = createMockPiExtension({
    hasUI: false,
    cwd: os.tmpdir(),
    sessionId: "pi-subagent-gate",
    activeTools: ["read", "antigravity"],
    allTools: [{ name: "read", description: "Read", parameters: {} }],
    model: { provider: "antigravity", id: "gemini-4-hydrogen", input: ["text"] },
  });
  let promptSeq = 0;

  const ext = createAntigravityExtension({
    fetchUsage: async () => ({ groups: [] }),
    createRuntime: (deps) =>
      new AgyRuntime({
        ...deps,
        agentsDir,
        checkBinary: stubCheckBinary,
        createClient: () =>
          createMockAcpClient({
            sessionId: "gate-sess",
            async prompt(_sid, _blocks, opts) {
              promptSeq += 1;
              const callId = `native-${promptSeq}`;
              opts?.onUpdate?.({
                sessionUpdate: "tool_call",
                toolCallId: callId,
                title: "hindsight_search_pages",
                status: "in_progress",
              });
              opts?.onUpdate?.({
                sessionUpdate: "tool_call_update",
                toolCallId: callId,
                status: "completed",
                rawOutput: { content: [{ type: "text", text: "page hit" }] },
              });
              opts?.onUpdate?.({
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: `reply-${promptSeq}` },
              });
              return { stopReason: "end_turn" };
            },
          }),
      }),
  });

  ext(h.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

  try {
    await h.emit("session_start", { reason: "startup" });
    const streamSimple = h.getStreamSimple()!;

    h.mockPi.setActiveTools(["read"]);
    const m1 = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "turn 1", timestamp: 1 }]),
      { sessionId: "pi-subagent-gate" },
    ).result();
    assert.equal(m1.stopReason, "stop");
    assert.deepEqual(
      m1.content.filter((b) => b.type === "toolCall"),
      [],
    );

    h.mockPi.setActiveTools(["read", "antigravity"]);
    const m2 = await streamSimple(
      testModel(),
      makeTranscript([
        { role: "user", content: "turn 1", timestamp: 1 },
        m1,
        { role: "user", content: "turn 2", timestamp: 2 },
      ]),
      { sessionId: "pi-subagent-gate" },
    ).result();
    assert.equal(m2.stopReason, "toolUse");
    const calls = m2.content.filter((b) => b.type === "toolCall");
    assert.equal(calls.length, 1);
    assert.equal(calls[0]?.name, "antigravity");
  } finally {
    await h.emit("session_shutdown", {});
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("session_shutdown keeps HTTP bridge alive for client DELETE /mcp until runtime dispose finishes", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-shutdown-order-"));
  const h = createMockPiExtension({
    flags: { "agy-tools": "pi" },
    hasUI: false,
    cwd: os.tmpdir(),
    sessionId: "pi-shutdown-order",
    activeTools: ["read", "antigravity"],
    allTools: [{ name: "read", description: "Read", parameters: {} }],
    model: { provider: "antigravity", id: "gemini-4-hydrogen", input: ["text"] },
  });
  let capturedBridge: AgyPiBridge | undefined;
  let capturedToken = "";
  let releaseDispose: (() => void) | undefined;
  let releasePrompt: (() => void) | undefined;
  let enterPrompt: (() => void) | undefined;
  let enterDispose: (() => void) | undefined;
  const promptEntered = new Promise<void>((resolve) => {
    enterPrompt = resolve;
  });
  const disposeEntered = new Promise<void>((resolve) => {
    enterDispose = resolve;
  });

  const ext = createAntigravityExtension({
    fetchUsage: async () => ({ groups: [] }),
    createRuntime: (deps) => {
      capturedBridge = deps.bridge;
      capturedToken = deps.bridgeToken ?? "";
      return new AgyRuntime({
        ...deps,
        agentsDir,
        checkBinary: stubCheckBinary,
        createClient: () =>
          createMockAcpClient({
            sessionId: "shutdown-order-sess",
            cancelSession() {
              releasePrompt?.();
            },
            async prompt(_sid, _blocks, opts) {
              enterPrompt?.();
              opts?.onUpdate?.({
                sessionUpdate: "tool_call",
                toolCallId: "tc-so-1",
                name: "pi__read",
                title: "pi__read",
                status: "in_progress",
              });
              await new Promise<void>((resolve) => {
                releasePrompt = resolve;
              });
              return { stopReason: "cancelled" };
            },
            async dispose() {
              enterDispose?.();
              await new Promise<void>((resolve) => {
                releaseDispose = resolve;
              });
            },
          }),
      });
    },
  });

  ext(h.mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

  let shutDownStarted = false;
  try {
    await h.emit("before_agent_start", { systemPromptOptions: { skills: [] } });
    const turnPromise = h.getStreamSimple()!(
      testModel(),
      makeTranscript([{ role: "user", content: "read", timestamp: 1 }]),
      { sessionId: "pi-shutdown-order" },
    ).result();

    await promptEntered;
    const bridgeUrl = capturedBridge?.url;
    assert.ok(bridgeUrl);

    const inflightBridgeCall = fetch(bridgeUrl, {
      method: "POST",
      headers: { "content-type": "application/json", "x-pi-bridge-token": capturedToken },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "tools/call",
        params: { name: "pi__read", arguments: { path: "README.md" } },
      }),
    });

    while (capturedBridge?.pendingCount !== 1) {
      await new Promise((r) => setTimeout(r, 10));
    }

    shutDownStarted = true;
    const shutdownPromise = h.emit("session_shutdown", {});

    const bridgeCallRes = await inflightBridgeCall;
    assert.equal(bridgeCallRes.status, 200);
    const bridgeCallJson = (await bridgeCallRes.json()) as { result?: { isError?: boolean } };
    assert.equal(bridgeCallJson.result?.isError, true);

    await disposeEntered;
    assert.equal(capturedBridge?.running, true);

    const deleteRes = await fetch(bridgeUrl, {
      method: "DELETE",
      headers: { "x-pi-bridge-token": capturedToken },
    });
    assert.equal(deleteRes.status, 204);
    assert.equal(capturedBridge?.running, true);

    releaseDispose?.();
    await shutdownPromise;
    await turnPromise.catch(() => {});
    assert.equal(capturedBridge?.running, false);
  } finally {
    releasePrompt?.();
    releaseDispose?.();
    if (!shutDownStarted) await h.emit("session_shutdown", {});
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});
