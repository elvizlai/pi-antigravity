import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { isContextOverflow, isRetryableAssistantError } from "@earendil-works/pi-ai";
import {
  ACP_INVALID_PARAMS_CODE,
  ACP_SESSION_NOT_FOUND_CODE,
  AcpProcessExitError,
} from "../src/acp/client.ts";
import { RETRY_AFTER_TOOL_CONTINUATION_PROMPT } from "../src/provider/prompt.ts";
import {
  AgyFirstResponseTimeoutError,
  AgyQuotaError,
  AgyRuntime,
  DEFAULT_FIRST_RESPONSE_TIMEOUT_MS,
} from "../src/provider/runtime.ts";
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

test("first-response stall disposes the worker without autoRetry and the next request recovers", async () => {
  let spawnCount = 0;
  let cancelCount = 0;
  let disposeCount = 0;
  const seenEnvs: Array<NodeJS.ProcessEnv | undefined> = [];

  const runtime = new AgyRuntime({
    cwd: "/work",
    toolMode: "native",
    firstResponseTimeoutMs: 40,
    checkBinary: stubCheckBinary,
    createClient: (opts) => {
      spawnCount += 1;
      seenEnvs.push(opts.env);
      const attempt = spawnCount;
      return createMockAcpClient({
        sessionId: `sess-${attempt}`,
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
            promptOpts?.onUpdate?.({ sessionUpdate: "usage_update", used: 0, size: 1_048_576 });
            return new Promise(() => {});
          }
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
        onDispose() {
          disposeCount += 1;
        },
      });
    },
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-s2",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  const firstMsg = await streamSimple(
    testModel(),
    makeTranscript([{ role: "user", content: "hello", timestamp: 1 }]),
    { env: { TEST_TOKEN: "abc" } },
  ).result();
  assert.equal(firstMsg.stopReason, "error");
  assert.match(firstMsg.errorMessage ?? "", /within .*s — cancelled stalled turn/);
  assert.equal(isRetryableAssistantError(firstMsg), false);
  assert.equal(cancelCount, 1);
  assert.equal(disposeCount, 1);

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

test("Pi retries transient RPC errors but only promotes early Pi-mode worker exits", async () => {
  const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-retry-"));
  const bridge = await startTestBridge("pi-retry", []);
  const exit = new AcpProcessExitError("agy acp exited with code 7");
  try {
    for (const [toolMode, error, partial, retry] of [
      ["native", new Error("503 Service Unavailable"), false, true],
      ["native", exit, false, false],
      ["pi", exit, false, true],
      ["pi", exit, true, false],
    ] as const) {
      const runtime = new AgyRuntime({
        cwd: "/work",
        agentsDir,
        bridge,
        toolMode,
        checkBinary: stubCheckBinary,
        createClient: () =>
          createMockAcpClient({
            async prompt(_sid, _blocks, opts) {
              if (partial)
                opts?.onUpdate?.({
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: "started" },
                });
              throw error;
            },
          }),
      });
      const stream = createAntigravityStreamSimple({
        getRuntime: () => runtime,
        getSessionId: () => "pi-transient",
        getBranchEntries: () => [],
        replayStore: new AgyReplayStore(),
      });
      try {
        const msg = await stream(
          testModel(),
          makeTranscript([{ role: "user", content: "hi", timestamp: 1 }]),
        ).result();
        assert.equal(msg.stopReason, "error");
        assert.match(msg.errorMessage ?? "", /503 Service Unavailable|exited with code 7/);
        assert.equal(isRetryableAssistantError(msg), retry);
      } finally {
        await runtime.dispose();
      }
    }
  } finally {
    await bridge.close();
    fs.rmSync(agentsDir, { recursive: true, force: true });
  }
});

test("AgyQuotaError maps to non-retryable Pi error (0 retries) and hooks/env work", async () => {
  let spawnCount = 0;
  const chunks = ["⚠ Individual ", "quota reached. Resets in 3h.\n"];
  const observedStreamEvents: unknown[] = [];
  let payloadSawPrompt = false;

  const runtime = new AgyRuntime({
    cwd: "/work",
    toolMode: "native",
    checkBinary: stubCheckBinary,
    createClient: () => {
      spawnCount += 1;
      return createMockAcpClient({
        sessionId: `q-${spawnCount}`,
        async prompt(_sid, blocks, opts) {
          assert.deepEqual(blocks, [{ type: "text", text: "rewritten" }]);
          for (const text of chunks) {
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text },
            });
          }
          return { stopReason: "end_turn" };
        },
      });
    },
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-quota",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  const msg = await streamSimple(
    testModel(),
    makeTranscript([{ role: "user", content: "ping", timestamp: 1 }]),
    {
      onPayload: (payload) => {
        const p = payload as { prompt: Array<{ type: string; text?: string }> };
        payloadSawPrompt = p.prompt[0]?.text === "ping";
        p.prompt[0].text = "rewritten";
        return p;
      },
      onProviderStreamEvent: (ev) => {
        observedStreamEvents.push(ev);
      },
    },
  ).result();
  assert.equal(payloadSawPrompt, true);
  assert.deepEqual(
    observedStreamEvents,
    chunks.map((text) => ({ type: "text_delta", text })),
  );
  assert.deepEqual(msg.content, []);
  assert.equal(msg.stopReason, "error");
  assert.match(msg.errorMessage ?? "", /quota exceeded/i);
  assert.equal(isRetryableAssistantError(msg), false);

  assert.equal(DEFAULT_FIRST_RESPONSE_TIMEOUT_MS, 120_000);
  assert.equal(new AgyFirstResponseTimeoutError(120_000).timeoutMs, 120_000);
  assert.match(new AgyQuotaError("Individual quota reached").message, /quota exceeded/i);
  await runtime.dispose();
});

test("post-tool-wave upstream error and quota banners preserve retryability, links, and zero usage", async () => {
  const appealUrl = "https://support.google.com/accounts/contact/suspended?id=abc123";
  const cases = [
    {
      banner: `\n⚠ Your account is blocked due to a Terms of Service violation.\n\nSubmit an appeal: ${appealUrl}\n`,
      retryable: false,
      match: /Terms of Service violation/,
      expectedUrl: appealUrl,
    },
    {
      banner: "\n⚠ UNAVAILABLE (code 503): Service temporarily unavailable.\n",
      retryable: true,
      match: /UNAVAILABLE \(code 503\)/,
    },
    {
      banner:
        "\n⚠ Our servers are experiencing high traffic right now, please try again in a minute. (RESOURCE_EXHAUSTED (code 429): 5-hour third-party usage limit reached)\n",
      retryable: false,
      match: /quota exceeded/i,
      expectedQuota:
        "Our servers are experiencing high traffic right now, please try again in a minute. (RESOURCE_EXHAUSTED (code 429): 5-hour third-party usage limit reached)",
    },
  ];

  for (const [idx, item] of cases.entries()) {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-banner-agents-"));
    const bridge = await startTestBridge(`pi-banner-${idx}`, [
      { name: "read", description: "read", parameters: {} },
    ]);
    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      bridge,
      toolMode: "pi",
      ensureBridge: async () => true,
      checkBinary: stubCheckBinary,
      createClient: () =>
        createMockAcpClient({
          sessionId: `banner-sess-${idx}`,
          async prompt(_sid, _blocks, opts) {
            opts?.onUpdate?.({ sessionUpdate: "usage_update", used: 25_000, size: 1_048_576 });
            await callBridgeTool(bridge, "pi__read", { path: "note.txt" });
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: item.banner },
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
      const msg1 = await streamSimple(testModel(), makeTranscript(messages)).result();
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

      const msg2 = await streamSimple(testModel(), makeTranscript(messages)).result();
      assert.equal(msg2.stopReason, "error");
      assert.equal(msg2.usage.totalTokens, 0);
      assert.equal(isRetryableAssistantError(msg2), item.retryable);
      assert.match(msg2.errorMessage ?? "", item.match);
      if (item.expectedUrl) assert.ok(msg2.errorMessage?.includes(item.expectedUrl));
      if (item.expectedQuota) assert.equal(runtime.lastQuotaError, item.expectedQuota);
    } finally {
      await runtime.dispose();
      await bridge.close();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }
});

test("transient NOT_FOUND (code 404) recovery: fail-fast on cold turn 1, retryable after progress, and non-empty tool-retry continuation", async () => {
  // 1. Cold Turn 1 immediate 404 -> non-retryable, no persisted state.
  {
    const persisted: AgyConversationState[] = [];
    const runtime = new AgyRuntime({
      cwd: "/work",
      toolMode: "native",
      checkBinary: stubCheckBinary,
      onPersistedState: (s) => persisted.push(s),
      createClient: () =>
        createMockAcpClient({
          sessionId: "cold-404-sess",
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

  // 2 & 3. Mid-turn 404 after tool wave + established Turn 2+ immediate 404 -> retryable.
  {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-404-retry-"));
    const bridge = await startTestBridge("pi-404-retry", [
      { name: "read", description: "read", parameters: {} },
    ]);
    const persisted: AgyConversationState[] = [];
    const seenPrompts: unknown[] = [];
    let newSessionCount = 0;
    let promptCall = 0;

    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      bridge,
      toolMode: "pi",
      ensureBridge: async () => true,
      checkBinary: stubCheckBinary,
      onPersistedState: (s) => persisted.push(s),
      createClient: () =>
        createMockAcpClient({
          async newSession() {
            newSessionCount += 1;
            return { sessionId: `retry-sess-${newSessionCount}` };
          },
          async prompt(_sid, blocks, opts) {
            promptCall += 1;
            seenPrompts.push(blocks);
            if (promptCall === 1) {
              opts?.onUpdate?.({ sessionUpdate: "usage_update", used: 25_000, size: 1_048_576 });
              await callBridgeTool(bridge, "pi__read", { path: "note.txt" });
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
      const msg1 = await streamSimple(testModel(), makeTranscript(messages), {
        sessionId: "pi-404-retry",
      }).result();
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

      const msg2 = await streamSimple(testModel(), makeTranscript(messages), {
        sessionId: "pi-404-retry",
      }).result();
      assert.equal(msg2.stopReason, "error");
      assert.equal(isRetryableAssistantError(msg2), true);
      assert.match(
        msg2.errorMessage ?? "",
        /Upstream provider returned an error: NOT_FOUND \(code 404\)/,
      );
      assert.equal(persisted.length, 1);
      assert.equal(persisted[0]?.turns, 1);

      const retryMsg = await streamSimple(testModel(), makeTranscript(messages), {
        sessionId: "pi-404-retry",
      }).result();
      assert.equal(retryMsg.stopReason, "stop");
      assert.equal(newSessionCount, 1);
      assert.deepEqual(seenPrompts[1], [
        { type: "text", text: RETRY_AFTER_TOOL_CONTINUATION_PROMPT },
      ]);

      const turn2 = await streamSimple(
        testModel(),
        makeTranscript([
          ...messages,
          retryMsg,
          { role: "user", content: "next turn", timestamp: 3 },
        ]),
        { sessionId: "pi-404-retry" },
      ).result();
      assert.equal(turn2.stopReason, "error");
      assert.equal(isRetryableAssistantError(turn2), true);
    } finally {
      await runtime.dispose();
      await bridge.close();
      fs.rmSync(agentsDir, { recursive: true, force: true });
    }
  }

  // 4. Mid-turn retry when resumeSession fails and falls back to seeded newSession.
  {
    const seenPrompts: unknown[] = [];
    let newSessionCount = 0;

    const runtime = new AgyRuntime({
      cwd: "/work",
      toolMode: "native",
      checkBinary: stubCheckBinary,
      createClient: () =>
        createMockAcpClient({
          async newSession() {
            newSessionCount += 1;
            return { sessionId: `fallback-sess-${newSessionCount}` };
          },
          async resumeSession() {
            throw new Error("session expired on worker");
          },
          async prompt(_sid, blocks, opts) {
            seenPrompts.push(blocks);
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "Reseeded answer." },
            });
            return { stopReason: "end_turn" };
          },
        }),
    });

    const marker = {
      type: "custom",
      customType: AGY_STATE_ENTRY_TYPE,
      data: {
        version: 1,
        kind: "conversation",
        toolMode: "native",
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
      const blocks = seenPrompts[0] as Array<{ type: string; text?: string }>;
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
  const bridge = await startTestBridge(
    "pi-stale-catalog",
    [{ name: "bash", description: "run bash", parameters: {} }],
    "tok-stale",
  );

  const workerEvents: Array<{ workerId: number; event: string }> = [];
  const seenPrompts: Array<{ workerId: number; sessionId: string; blocks: unknown[] }> = [];
  let workerSeq = 0;

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    bridge,
    bridgeToken: "tok-stale",
    toolMode: "pi",
    ensureBridge: async () => true,
    checkBinary: stubCheckBinary,
    createClient: () => {
      const workerId = ++workerSeq;
      workerEvents.push({ workerId, event: "spawn" });
      return createMockAcpClient({
        async newSession() {
          workerEvents.push({ workerId, event: "newSession" });
          return { sessionId: `stale-sess-${workerId}` };
        },
        async resumeSession(opts) {
          workerEvents.push({ workerId, event: `resumeSession:${opts.sessionId}` });
          return { sessionId: opts.sessionId };
        },
        async prompt(sid, blocks, opts) {
          seenPrompts.push({ workerId, sessionId: sid, blocks: [...blocks] });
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
          if (workerId === 2 && seenPrompts.filter((p) => p.workerId === 2).length === 1) {
            opts?.onUpdate?.({
              sessionUpdate: "tool_call",
              toolCallId: "tc-stale-bash",
              name: "pi__bash",
              title: "pi__bash",
              status: "in_progress",
            });
            await callBridgeTool(bridge, "pi__bash", { command: "pwd" }, { token: "tok-stale" });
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
          if (workerId === 3) {
            if (seenPrompts.filter((p) => p.workerId === 3).length === 1) {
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
          if (workerId === 4) {
            if (seenPrompts.filter((p) => p.workerId === 4).length === 1) {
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
        onDispose() {
          workerEvents.push({ workerId, event: "dispose" });
        },
      });
    },
  });

  const streamSimple = createAntigravityStreamSimple({
    getRuntime: () => runtime,
    getSessionId: () => "pi-stale-catalog",
    getBranchEntries: () => [],
    replayStore: new AgyReplayStore(),
  });

  try {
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
    await new Promise((r) => setTimeout(r, 10));
    assert.ok(workerEvents.some((e) => e.workerId === 2 && e.event === "dispose"));

    const wave2Retry = await streamSimple(testModel(), makeTranscript(messages), {
      sessionId: "pi-stale-catalog",
    }).result();
    assert.equal(wave2Retry.stopReason, "stop");
    assert.deepEqual(wave2Retry.content, [{ type: "text", text: "Turn 1 recovered after tool." }]);
    assert.ok(
      workerEvents.some((e) => e.workerId === 3 && e.event === "resumeSession:stale-sess-2"),
    );
    assert.deepEqual(seenPrompts.find((p) => p.workerId === 3)?.blocks, [
      { type: "text", text: RETRY_AFTER_TOOL_CONTINUATION_PROMPT },
    ]);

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
  const makeConfigOptions = (thought = "high") => [
    { id: "mode", category: "mode", type: "select", currentValue: "default" },
    { id: "model", category: "model", type: "select", currentValue: "gemini-4-hydrogen" },
    {
      id: "thought_level",
      category: "thought_level",
      type: "select",
      currentValue: thought,
      options: [
        { value: "low", name: "Low" },
        { value: "high", name: "High" },
      ],
    },
  ];

  const runtime = new AgyRuntime({
    cwd: "/work",
    agentsDir,
    toolMode: "native",
    checkBinary: stubCheckBinary,
    createClient: () => {
      spawnCount += 1;
      return createMockAcpClient({
        async newSession() {
          newCount += 1;
          return { sessionId: `sess-new-${newCount}`, configOptions: makeConfigOptions() };
        },
        async resumeSession(opts) {
          if (resumeBehavior === "fail") {
            throw Object.assign(new Error(`Session not found: ${opts.sessionId} (code -32002)`), {
              code: ACP_SESSION_NOT_FOUND_CODE,
            });
          }
          return { sessionId: opts.sessionId, configOptions: makeConfigOptions() };
        },
        async setConfigOption(_sid, configId, value) {
          setConfigCount += 1;
          if (failConfigCode !== undefined) {
            const code = failConfigCode;
            failConfigCode = undefined;
            const message = configId === "model" ? `Unknown model ID: ${value}` : "RPC error";
            throw Object.assign(new Error(`${message} (code ${code})`), { code });
          }
          return {
            configOptions: makeConfigOptions(configId === "thought_level" ? value : "high"),
          };
        },
        async prompt(sid, blocks, opts) {
          const text = blocks.map((b) => (b.type === "text" ? b.text : "[image]")).join("\n");
          prompts.push({ sessionId: sid, text });
          opts?.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "ok" },
          });
          return { stopReason: "end_turn" };
        },
      });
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
        toolMode: "native",
        sessionId: "pi-32002-cfg",
        conversationId: "sess-new-1",
        cwd: "/work",
        turns: 1,
      },
    });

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

    failConfigCode = -32602;
    const setBefore = setConfigCount;
    const t4 = await streamSimple(
      { ...testModel(), id: "gemini-4-argon" },
      makeTranscript([
        { role: "user", content: "first", timestamp: 1 },
        t3,
        { role: "user", content: "fourth", timestamp: 4 },
      ]),
      { reasoning: "low" },
    ).result();
    assert.equal(t4.stopReason, "error");
    assert.match(t4.errorMessage ?? "", /gemini-4-argon.*-32602.*\/agy-models.*\/model/);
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
    toolMode: "native",
    checkBinary: stubCheckBinary,
    createClient: () => {
      spawnCount += 1;
      return createMockAcpClient({
        sessionId: "sess-prompt-1",
        async resumeSession(opts) {
          resumeCount += 1;
          return { sessionId: opts.sessionId };
        },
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
        onDispose() {
          disposeCount += 1;
        },
      });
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
        toolMode: "native",
        sessionId: "pi-32002-prompt",
        conversationId: "sess-prompt-1",
        cwd: "/work",
        turns: 1,
      },
    });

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

test("up-front -32602 prompt validation error preserves warm single-process ACP client and recovers on next valid prompt", async () => {
  // 1. Alive client preserves warm process and session across -32602 errors.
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
      toolMode: "native",
      checkBinary: stubCheckBinary,
      createClient: () => {
        spawnCount += 1;
        return createMockAcpClient({
          async newSession() {
            newCount += 1;
            return { sessionId: `sess-32602-${newCount}` };
          },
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
          onDispose() {
            disposeCount += 1;
          },
        });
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

      const t2 = await streamSimple(
        model,
        makeTranscript([{ role: "user", content: "valid prompt", timestamp: 2 }]),
      ).result();
      assert.equal(t2.stopReason, "stop");
      assert.equal(spawnCount, 1);
      assert.equal(newCount, 1);
      assert.equal(disposeCount, 0);

      branchEntries.push({
        type: "custom",
        customType: AGY_STATE_ENTRY_TYPE,
        data: {
          version: 1,
          kind: "conversation",
          toolMode: "native",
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

  // 2. If client dies concurrently with -32602 (client.isAlive === false), dead client is disposed.
  {
    const agentsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-32602-dead-"));
    let disposeCount = 0;
    let alive = true;

    const runtime = new AgyRuntime({
      cwd: "/work",
      agentsDir,
      toolMode: "native",
      checkBinary: stubCheckBinary,
      createClient: () =>
        createMockAcpClient({
          sessionId: "sess-32602-dead",
          get isAlive() {
            return alive;
          },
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

test("streamSimple emits stopReason pending on start and runtime classifies cold-turn banners for Pi autoRetry", async () => {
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
    {
      banner: "\n⚠ Your AI credits balance is too low to continue.\n",
      retryable: false,
      match: /quota exceeded/i,
      expectedQuota: "Your AI credits balance is too low to continue.",
    },
    {
      banner: "\n5-hour usage limit reached\n",
      retryable: false,
      match: /quota exceeded/i,
      expectedQuota: "5-hour usage limit reached",
    },
    {
      banner: "⚠ NON_RETRYABLE_QUOTA_EXCEEDED (code 429): Request denied due to account limit.",
      retryable: false,
      match: /^Antigravity quota exceeded: NON_RETRYABLE_QUOTA_EXCEEDED \(code 429\)/,
      expectedQuota:
        "NON_RETRYABLE_QUOTA_EXCEEDED (code 429): Request denied due to account limit.",
    },
  ];

  for (const item of cases) {
    const runtime = new AgyRuntime({
      cwd: "/work",
      toolMode: "native",
      checkBinary: stubCheckBinary,
      createClient: () =>
        createMockAcpClient({
          sessionId: "sess-classify",
          async prompt(_sid, _blocks, opts) {
            opts?.onUpdate?.({
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: item.banner },
            });
            return { stopReason: "end_turn" };
          },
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
        if (ev.type === "start") startStopReason = ev.partial.stopReason;
      }
      assert.equal(startStopReason, "pending");
      const msg = await stream.result();
      assert.equal(msg.stopReason, "error");
      assert.deepEqual(msg.content, [], item.banner);
      assert.equal(isRetryableAssistantError(msg), item.retryable, item.banner);
      assert.match(msg.errorMessage ?? "", item.match);
      if (item.expectedQuota) assert.equal(runtime.lastQuotaError, item.expectedQuota);
    } finally {
      await runtime.dispose();
    }
  }
});
