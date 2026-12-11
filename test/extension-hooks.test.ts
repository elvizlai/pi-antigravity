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
import { makeTranscript, testModel } from "./runtime-test-helpers.ts";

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
    assert.match(doctorReport, /- Tool mode: acp:agy/);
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

const STALE_EXTENSION_CTX_ERROR =
  "This extension ctx is stale after session replacement or reload. Do not use a captured pi or command ctx after ctx.newSession(), ctx.fork(), ctx.switchSession(), or ctx.reload(). For newSession, fork, and switchSession, move post-replacement work into withSession and use the ctx passed to withSession. For reload, do not use the old ctx after await ctx.reload().";

function createStaleAwareExtensionHarness() {
  const flagValues = new Map<string, unknown>([["agy-tools", "agy"]]);
  const handlers = new Map<
    string,
    Array<(event: unknown, ctx: unknown) => Promise<unknown> | unknown>
  >();
  const commands = new Map<string, { handler: (args: string, ctx: unknown) => Promise<void> }>();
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
    registerCommand(name: string, def: { handler: (args: string, ctx: unknown) => Promise<void> }) {
      commands.set(name, def);
    },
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
    commands,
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

test("refreshUsageSummary backs off after failure and resets backoff after /agy-usage success", async () => {
  const harness = createStaleAwareExtensionHarness();
  let fetchCalls = 0;
  let shouldFail = true;

  const ext = createAntigravityExtension({
    fetchUsage: async () => {
      fetchCalls += 1;
      if (shouldFail) {
        throw new Error("Please sign in to view account usage.");
      }
      return { groups: [] };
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

  try {
    await harness.emit("session_start", {});
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(fetchCalls, 1);

    // Subsequent agent_settled while in error backoff must not immediately re-run fetchUsage.
    await harness.emit("agent_settled", {});
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(fetchCalls, 1);

    // Manual /agy-usage (non-tui ctx.mode === undefined -> direct fetch) succeeds and resets backoff + refreshes TTL.
    shouldFail = false;
    await harness.commands.get("agy-usage")?.handler("", harness.mockCtx);
    assert.equal(fetchCalls, 2);

    await harness.emit("agent_settled", {});
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(fetchCalls, 2);
  } finally {
    await harness.emit("session_shutdown", {});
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
            checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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
                calls.push(`fork:${opts.sessionId}:${opts.messageId}`);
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
      assert.deepEqual(calls, ["init", "fork:agy-parent-1:step-4"]);
      const forkedMarker = harness.branchEntries.at(-1) as { data?: AgyConversationState };
      assert.equal(forkedMarker?.data?.conversationId, "agy-forked-1");
      assert.equal(forkedMarker?.data?.turns, 2);
      assert.equal(forkedMarker?.data?.lastMessageId, "step-4");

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
      let seenMessageId: string | undefined;
      let newCount = 0;
      const harness = createForkExtensionHarness(parentEntries, "pi-clone-inflight");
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
                newCount += 1;
                return { sessionId: "agy-new-unexpected" };
              },
              async resumeSession(opts) {
                return { sessionId: opts.sessionId };
              },
              async forkSession(opts) {
                seenMessageId = opts.messageId;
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
      assert.equal(seenMessageId, "step-4");
      assert.deepEqual(prompts, [{ sessionId: "agy-forked-inflight", text: "fast prompt" }]);
      await harness.emit("session_shutdown", {});
    }

    // 3. Fork RPC failure (-32002) and markers lacking lastMessageId both fall back cleanly to seeded newSession.
    for (const variant of ["fork-error", "missing-message-id"] as const) {
      let forkCount = 0;
      const prompts: Array<{ sessionId: string; text: string }> = [];
      const harness = createForkExtensionHarness(
        variant === "missing-message-id" ? noMessageIdEntries : parentEntries,
        `pi-${variant}`,
      );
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
        previousSessionFile:
          variant === "missing-message-id" ? noMessageIdParentFile : cleanParentFile,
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
        checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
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

  const flagValues = new Map<string, unknown>();
  const handlers = new Map<
    string,
    Array<(event: unknown, ctx: unknown) => Promise<unknown> | unknown>
  >();
  let registeredProvider:
    | { streamSimple: ReturnType<typeof createAntigravityStreamSimple> }
    | undefined;
  let capturedBridge: AgyPiBridge | undefined;
  let releasePrompt1: (() => void) | undefined;

  const mockPi = {
    registerFlag() {},
    getFlag: (name: string) => flagValues.get(name),
    getAllTools: () => [{ name: "read", description: "Read", parameters: {} }],
    getActiveTools: () => ["read"],
    setActiveTools() {},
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
    hasUI: false,
    cwd: workDir,
    model: { provider: "antigravity", id: "gemini-4-hydrogen", input: ["text", "image"] },
    sessionManager: {
      getSessionId: () => "pi-preflight",
      getBranch: () => [],
      getEntries: () => [],
    },
    ui: { theme: { fg: (_l: string, t: string) => t }, setStatus() {}, notify() {} },
  };

  const emitToolCall = async (event: Record<string, unknown>) => {
    for (const handler of handlers.get("tool_call") ?? []) {
      const res = await handler(event, mockCtx);
      if (res !== undefined) return res;
    }
    return undefined;
  };

  const ext = createAntigravityExtension({
    fetchUsage: async () => ({ groups: [] }),
    createRuntime: (deps) => {
      capturedBridge = deps.bridge;
      return new AgyRuntime({
        ...deps,
        agentsDir,
        checkBinary: async () => ({ binary: "agy", version: "1.5.28" }),
        createClient: () => ({
          isAlive: true,
          async initialize() {
            return { protocolVersion: 1 };
          },
          async newSession() {
            return { sessionId: "preflight-sess" };
          },
          async resumeSession() {
            return { sessionId: "preflight-sess" };
          },
          async setConfigOption() {
            return {};
          },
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
            await fetch(capturedBridge!.url!, {
              method: "POST",
              headers: {
                "content-type": "application/json",
                "x-pi-bridge-token": deps.bridgeToken ?? "",
              },
              body: JSON.stringify({
                jsonrpc: "2.0",
                id: 1,
                method: "tools/call",
                params: { name: "pi__read", arguments: { path: "huge.pdf" } },
              }),
            });
            await new Promise<void>((resolve) => {
              releasePrompt1 = resolve;
            });
            return { stopReason: "cancelled" };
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

    const msg1 = await streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "read huge.pdf", timestamp: 1 }]),
      { sessionId: "pi-preflight" },
    ).result();
    const call = msg1.content.find((b) => b.type === "toolCall");
    assert.ok(call && call.type === "toolCall");

    const blocked = (await emitToolCall({
      toolCallId: call.id,
      toolName: "read",
      input: { path: "huge.pdf" },
    })) as { block?: boolean; reason?: string } | undefined;
    assert.equal(blocked?.block, true);
    assert.match(blocked?.reason ?? "", /exceeds inline|21\.0 MB/);

    assert.equal(
      await emitToolCall({
        toolCallId: call.id,
        toolName: "read",
        input: { path: "small.pdf" },
      }),
      undefined,
    );
    assert.equal(
      await emitToolCall({
        toolCallId: "not-pending",
        toolName: "read",
        input: { path: "huge.pdf" },
      }),
      undefined,
    );
  } finally {
    for (const handler of handlers.get("session_shutdown") ?? []) {
      await handler({}, mockCtx);
    }
    fs.rmSync(workDir, { recursive: true, force: true });
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("createAntigravityExtension dynamically gates native wrapper replay on active tools", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-subagent-gate-"));
  const handlers = new Map<
    string,
    Array<(event: unknown, ctx: unknown) => Promise<unknown> | unknown>
  >();
  let activeTools: string[] = ["read", "antigravity"];
  let registeredProvider:
    | { streamSimple: ReturnType<typeof createAntigravityStreamSimple> }
    | undefined;
  let promptSeq = 0;

  const mockPi = {
    registerFlag() {},
    getFlag: () => undefined,
    getAllTools: () => [{ name: "read", description: "Read", parameters: {} }],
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
    hasUI: false,
    cwd: os.tmpdir(),
    model: { provider: "antigravity", id: "gemini-4-hydrogen", input: ["text"] },
    sessionManager: {
      getSessionId: () => "pi-subagent-gate",
      getBranch: () => [],
      getEntries: () => [],
    },
    ui: { theme: { fg: (_l: string, t: string) => t }, setStatus() {}, notify() {} },
  };

  const ext = createAntigravityExtension({
    fetchUsage: async () => ({ groups: [] }),
    createRuntime: (deps) =>
      new AgyRuntime({
        ...deps,
        agentsDir,
        checkBinary: async () => ({ binary: "agy", version: "1.5.29" }),
        createClient: () => ({
          isAlive: true,
          async initialize() {
            return { protocolVersion: 1 };
          },
          async newSession() {
            return { sessionId: "gate-sess" };
          },
          async resumeSession() {
            return { sessionId: "gate-sess" };
          },
          async setConfigOption() {
            return {};
          },
          cancelSession() {},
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
          async dispose() {},
        }),
      }),
  });

  ext(mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

  try {
    for (const handler of handlers.get("session_start") ?? []) {
      await handler({ reason: "startup" }, mockCtx);
    }
    const streamSimple = registeredProvider?.streamSimple;
    assert.ok(streamSimple);

    // Simulate pi-subagents restricting active tools and stripping `antigravity`.
    mockPi.setActiveTools(["read"]);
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

    // Re-enabling `antigravity` restores wrapper replay.
    mockPi.setActiveTools(["read", "antigravity"]);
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
    for (const handler of handlers.get("session_shutdown") ?? []) {
      await handler({}, mockCtx);
    }
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("session_shutdown keeps HTTP bridge alive for client DELETE /mcp until runtime dispose finishes", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-shutdown-order-"));
  const flagValues = new Map<string, unknown>([["agy-tools", "pi"]]);
  const handlers = new Map<
    string,
    Array<(event: unknown, ctx: unknown) => Promise<unknown> | unknown>
  >();
  let registeredProvider:
    | { streamSimple: ReturnType<typeof createAntigravityStreamSimple> }
    | undefined;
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

  const mockPi = {
    registerFlag() {},
    getFlag: (name: string) => flagValues.get(name),
    getAllTools: () => [{ name: "read", description: "Read", parameters: {} }],
    getActiveTools: () => ["read", "antigravity"],
    setActiveTools() {},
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
    hasUI: false,
    cwd: os.tmpdir(),
    model: { provider: "antigravity", id: "gemini-4-hydrogen", input: ["text"] },
    sessionManager: {
      getSessionId: () => "pi-shutdown-order",
      getBranch: () => [],
      getEntries: () => [],
    },
    ui: { theme: { fg: (_l: string, t: string) => t }, setStatus() {}, notify() {} },
  };

  const ext = createAntigravityExtension({
    fetchUsage: async () => ({ groups: [] }),
    createRuntime: (deps) => {
      capturedBridge = deps.bridge;
      capturedToken = deps.bridgeToken ?? "";
      return new AgyRuntime({
        ...deps,
        agentsDir,
        checkBinary: async () => ({ binary: "agy", version: "1.5.29" }),
        createClient: () => ({
          isAlive: true,
          async initialize() {
            return { protocolVersion: 1 };
          },
          async newSession() {
            return { sessionId: "shutdown-order-sess" };
          },
          async resumeSession() {
            return { sessionId: "shutdown-order-sess" };
          },
          async setConfigOption() {
            return {};
          },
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

  ext(mockPi as unknown as Parameters<typeof antigravityExtension>[0]);

  let shutDownStarted = false;
  try {
    for (const handler of handlers.get("before_agent_start") ?? []) {
      await handler({ systemPromptOptions: { skills: [] } }, mockCtx);
    }
    const streamSimple = registeredProvider?.streamSimple;
    assert.ok(streamSimple);

    // Kick off a turn, wait until runtime owns the bridge handler, then fire an in-flight bridged tool call.
    const turnPromise = streamSimple(
      testModel(),
      makeTranscript([{ role: "user", content: "read", timestamp: 1 }]),
      { sessionId: "pi-shutdown-order" },
    ).result();

    await promptEntered;
    const bridgeUrl = capturedBridge?.url;
    assert.ok(bridgeUrl);

    const inflightBridgeCall = fetch(bridgeUrl, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-pi-bridge-token": capturedToken,
      },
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
    const shutdownPromise = Promise.all(
      (handlers.get("session_shutdown") ?? []).map((handler) => handler({}, mockCtx)),
    );

    // Bridged HTTP call must unblock immediately with isError: true when shutdown starts.
    const bridgeCallRes = await inflightBridgeCall;
    assert.equal(bridgeCallRes.status, 200);
    const bridgeCallJson = (await bridgeCallRes.json()) as { result?: { isError?: boolean } };
    assert.equal(bridgeCallJson.result?.isError, true);

    await disposeEntered;
    assert.equal(capturedBridge?.running, true);

    // Simulated agy ACP shutdown sending DELETE /mcp while client.dispose() is still closing.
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
    if (!shutDownStarted) {
      for (const handler of handlers.get("session_shutdown") ?? []) {
        await handler({}, mockCtx);
      }
    }
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});
