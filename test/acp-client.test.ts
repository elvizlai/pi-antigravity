import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import test from "node:test";
import { getAgyBinary } from "../src/acp/binary.ts";
import {
  ACP_AUTH_REQUIRED_CODE,
  ACP_INVALID_PARAMS_CODE,
  ACP_SESSION_NOT_FOUND_CODE,
  AcpRequestStallError,
  AgyAcpClient,
  isAcpAuthRequiredError,
  isAcpInvalidParamsError,
  isAcpSessionNotFoundError,
} from "../src/acp/client.ts";

type SpawnProcessFn = NonNullable<ConstructorParameters<typeof AgyAcpClient>[0]["spawnProcess"]>;

function spawnMockAcpProcess(
  script: string,
  _binary: string,
  _args: string[],
  options: Parameters<typeof spawn>[2],
) {
  return spawn(process.execPath, ["-e", script], options);
}

const MOCK_ACP_SERVER_SCRIPT = `
const readline = require("node:readline");
const rl = readline.createInterface({ input: process.stdin });
let promptTimer;
rl.on("line", (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.method === "initialize") {
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      id: msg.id,
      result: { protocolVersion: 1, agentInfo: { name: "mock-agy", version: "1.5.28" } }
    }) + "\\n");
    return;
  }
  if (msg.method === "session/new") {
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        sessionId: "sess-1",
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
          { id: "model", category: "model", type: "select", currentValue: "gemini-4-neon" }
        ]
      }
    }) + "\\n");
    return;
  }
  if (msg.method === "session/resume") {
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      id: msg.id,
      error: { code: -32002, message: "session not found" }
    }) + "\\n");
    return;
  }
  if (msg.method === "session/prompt") {
    const sid = msg.params.sessionId;
    const text = (msg.params.prompt && msg.params.prompt[0] && msg.params.prompt[0].text) || "";
    if (text === "hang-until-cancel") {
      // Wait silently for session/cancel notification.
      return;
    }
    if (text === "ask-permission") {
      process.stdout.write(JSON.stringify({
        jsonrpc: "2.0",
        id: "perm-1",
        method: "session/request_permission",
        params: {
          sessionId: sid,
          toolCall: { toolCallId: "tc-1", title: "bash" },
          options: [{ optionId: "allow_once", kind: "allow_once" }]
        }
      }) + "\\n");
    }
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      method: "session/update",
      params: {
        sessionId: sid,
        update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "hello:" + text } }
      }
    }) + "\\n");
    promptTimer = setTimeout(() => {
      process.stdout.write(JSON.stringify({
        jsonrpc: "2.0",
        id: msg.id,
        result: { stopReason: "end_turn", usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 } }
      }) + "\\n");
    }, 10);
    return;
  }
  if (msg.method === "session/cancel") {
    clearTimeout(promptTimer);
    // Cancel pending prompt request if needed cleanly via close or cancelled response.
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId: msg.params.sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "" } } }
    }) + "\\n");
  }
});
`;

test("AgyAcpClient initialize, newSession, resumeSession missing error, prompt updates, and dispose", async () => {
  let capturedArgs: string[] | undefined;
  const client = new AgyAcpClient({
    binary: process.execPath,
    cwd: process.cwd(),
    env: { CUSTOM_ENV_FLAG: "yes" },
    spawnProcess: ((binary: string, args: string[], options: Parameters<typeof spawn>[2]) => {
      capturedArgs = args;
      return spawnMockAcpProcess(MOCK_ACP_SERVER_SCRIPT, binary, args, options);
    }) as unknown as SpawnProcessFn,
  });

  try {
    assert.deepEqual(capturedArgs, ["acp", "--dangerously-skip-permissions"]);
    const init = await client.initialize();
    assert.equal(init.protocolVersion, 1);
    assert.equal(init.agentInfo?.name, "mock-agy");

    const session = await client.newSession({ cwd: process.cwd() });
    assert.equal(session.sessionId, "sess-1");

    await assert.rejects(
      () => client.resumeSession({ sessionId: "missing-id", cwd: process.cwd() }),
      (err: unknown) =>
        isAcpSessionNotFoundError(err) && /session not found/i.test((err as Error).message),
    );

    const chunks: string[] = [];
    const result = await client.prompt("sess-1", [{ type: "text", text: "ask-permission" }], {
      onUpdate: (u) => {
        const content = u.content as { text?: string } | undefined;
        if (content?.text) chunks.push(content.text);
      },
    });
    assert.equal(result.stopReason, "end_turn");
    assert.equal(result.usage?.totalTokens, 15);
    assert.deepEqual(chunks, ["hello:ask-permission"]);
  } finally {
    await client.dispose(100);
    assert.equal(client.isAlive, false);
  }
});

test("AgyAcpClient aborts prompt via AbortSignal and kills process tree on dispose", async () => {
  const client = new AgyAcpClient({
    binary: process.execPath,
    cwd: process.cwd(),
    cancelGraceMs: 50,
    spawnProcess: ((binary: string, args: string[], options: Parameters<typeof spawn>[2]) =>
      spawnMockAcpProcess(
        MOCK_ACP_SERVER_SCRIPT,
        binary,
        args,
        options,
      )) as unknown as SpawnProcessFn,
  });

  try {
    await client.initialize();
    await client.newSession({ cwd: process.cwd() });

    const abort = new AbortController();
    const timer = setTimeout(() => abort.abort(), 30);
    await assert.rejects(
      () =>
        client.prompt("sess-1", [{ type: "text", text: "hang-until-cancel" }], {
          signal: abort.signal,
          cancelGraceMs: 50,
        }),
      (err: unknown) => err instanceof Error && err.name === "AbortError",
    );
    clearTimeout(timer);
  } finally {
    await client.dispose(50);
  }
});

test("Live agy acp initialize handshake (non-LLM smoke test when agy CLI >= 1.5.28 is present)", async (t) => {
  let binary: string;
  try {
    binary = getAgyBinary();
  } catch {
    t.skip("agy CLI binary not installed");
    return;
  }

  const client = new AgyAcpClient({
    binary,
    cwd: process.cwd(),
  });
  try {
    const init = await client.initialize();
    assert.equal(init.protocolVersion, 1);
    assert.ok(init.agentInfo?.name, "expected ACP agentInfo.name from live agy acp");
    const caps = init.agentCapabilities as
      | {
          promptCapabilities?: { image?: boolean; audio?: boolean; embeddedContext?: boolean };
          sessionCapabilities?: { fork?: unknown };
          mcpCapabilities?: { http?: boolean };
        }
      | undefined;
    assert.equal(caps?.promptCapabilities?.image, true, "expected promptCapabilities.image");
    assert.equal(
      caps?.promptCapabilities?.embeddedContext,
      true,
      "expected promptCapabilities.embeddedContext",
    );
    assert.equal(caps?.promptCapabilities?.audio, true, "expected promptCapabilities.audio");
    assert.ok(caps?.sessionCapabilities?.fork !== undefined, "expected sessionCapabilities.fork");
    assert.equal(caps?.mcpCapabilities?.http, true, "expected single-process mcpCapabilities.http");
  } finally {
    await client.dispose(300);
  }
});

test("AgyAcpClient initialize and newSession honor AbortSignal and timeoutMs", async () => {
  const hangInitScript = `
    const readline = require("node:readline");
    const rl = readline.createInterface({ input: process.stdin });
    rl.on("line", () => {});
  `;
  const client1 = new AgyAcpClient({
    binary: process.execPath,
    cwd: process.cwd(),
    spawnProcess: ((binary: string, args: string[], options: Parameters<typeof spawn>[2]) =>
      spawnMockAcpProcess(hangInitScript, binary, args, options)) as unknown as SpawnProcessFn,
  });
  try {
    const abort = new AbortController();
    const timer = setTimeout(() => abort.abort(), 20);
    await assert.rejects(
      () => client1.initialize({ signal: abort.signal }),
      (err: unknown) => err instanceof Error && err.name === "AbortError",
    );
    clearTimeout(timer);
  } finally {
    await client1.dispose(50);
  }

  const hangNewSessionScript = `
    const readline = require("node:readline");
    const rl = readline.createInterface({ input: process.stdin });
    rl.on("line", (line) => {
      if (!line.trim()) return;
      const msg = JSON.parse(line);
      if (msg.method === "initialize") {
        process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1 } }) + "\\n");
      }
    });
  `;
  const client2 = new AgyAcpClient({
    binary: process.execPath,
    cwd: process.cwd(),
    spawnProcess: ((binary: string, args: string[], options: Parameters<typeof spawn>[2]) =>
      spawnMockAcpProcess(
        hangNewSessionScript,
        binary,
        args,
        options,
      )) as unknown as SpawnProcessFn,
  });
  try {
    await client2.initialize({ timeoutMs: 500 });
    await assert.rejects(
      () => client2.newSession({ cwd: process.cwd(), timeoutMs: 30 }),
      (err: unknown) =>
        err instanceof AcpRequestStallError &&
        err.method === "session/new" &&
        !/timed?\s*out/i.test(err.message),
    );
  } finally {
    await client2.dispose(50);
  }
});

test("AgyAcpClient.dispose sends SIGTERM after stdin EOF grace and escalates to SIGKILL when ignored", async (t) => {
  if (process.platform === "win32") {
    t.skip("POSIX SIGTERM/SIGKILL escalation test");
    return;
  }

  const trapSigtermScript = `
    process.on("SIGTERM", () => {
      process.stderr.write("saw-sigterm\\n");
      process.exit(0);
    });
    const readline = require("node:readline");
    const rl = readline.createInterface({ input: process.stdin });
    rl.on("line", (line) => {
      if (!line.trim()) return;
      const msg = JSON.parse(line);
      if (msg.method === "initialize") {
        process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1 } }) + "\\n");
      }
    });
    process.stdin.on("end", () => {
      // Ignore stdin EOF so dispose must escalate to SIGTERM.
    });
    setInterval(() => {}, 1000);
  `;
  const client1 = new AgyAcpClient({
    binary: process.execPath,
    cwd: process.cwd(),
    spawnProcess: ((binary: string, args: string[], options: Parameters<typeof spawn>[2]) =>
      spawnMockAcpProcess(trapSigtermScript, binary, args, options)) as unknown as SpawnProcessFn,
  });
  await client1.initialize();
  await client1.dispose(30);
  assert.equal(client1.isAlive, false);
  assert.match(client1.stderrTail, /saw-sigterm/);

  const ignoreSigtermScript = `
    process.on("SIGTERM", () => {});
    const readline = require("node:readline");
    const rl = readline.createInterface({ input: process.stdin });
    rl.on("line", (line) => {
      if (!line.trim()) return;
      const msg = JSON.parse(line);
      if (msg.method === "initialize") {
        process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1 } }) + "\\n");
      }
    });
    setInterval(() => {}, 1000);
  `;
  const client2 = new AgyAcpClient({
    binary: process.execPath,
    cwd: process.cwd(),
    spawnProcess: ((binary: string, args: string[], options: Parameters<typeof spawn>[2]) =>
      spawnMockAcpProcess(ignoreSigtermScript, binary, args, options)) as unknown as SpawnProcessFn,
  });
  await client2.initialize();
  await client2.dispose(30);
  assert.equal(client2.isAlive, false);
});

test("isAcpSessionNotFoundError, isAcpInvalidParamsError, and AgyAcpClient.forkSession handle errors and responses", async () => {
  const errNotFound = Object.assign(new Error("Session not found: abc (code -32002)"), {
    code: ACP_SESSION_NOT_FOUND_CODE,
  });
  const errInvalidParams = Object.assign(new Error("Invalid params (code -32602)"), {
    code: ACP_INVALID_PARAMS_CODE,
  });
  assert.equal(isAcpSessionNotFoundError(errNotFound), true);
  assert.equal(isAcpSessionNotFoundError(errInvalidParams), false);
  assert.equal(isAcpSessionNotFoundError({ code: -32002 }), false);
  assert.equal(isAcpInvalidParamsError(errInvalidParams), true);
  assert.equal(isAcpInvalidParamsError(errNotFound), false);
  assert.equal(isAcpInvalidParamsError({ code: ACP_INVALID_PARAMS_CODE }), false);

  const forkServerScript = `
    const readline = require("node:readline");
    const rl = readline.createInterface({ input: process.stdin });
    rl.on("line", (line) => {
      if (!line.trim()) return;
      const msg = JSON.parse(line);
      if (msg.method === "initialize") {
        process.stdout.write(JSON.stringify({
          jsonrpc: "2.0",
          id: msg.id,
          result: {
            protocolVersion: 1,
            agentCapabilities: { sessionCapabilities: { fork: {} } },
            agentInfo: { name: "mock-agy", version: "1.5.28" }
          }
        }) + "\\n");
        return;
      }
      if (msg.method === "session/list") {
        process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { sessions: [] } }) + "\\n");
        return;
      }
      if (msg.method === "session/new") {
        process.stdout.write(JSON.stringify({
          jsonrpc: "2.0",
          id: msg.id,
          result: {
            sessionId: "new-1",
            appendEcho: msg.params?._meta?.antigravity?.systemPrompt?.append,
          }
        }) + "\\n");
        return;
      }
      if (msg.method === "session/resume") {
        process.stdout.write(JSON.stringify({
          jsonrpc: "2.0",
          id: msg.id,
          result: {
            sessionId: msg.params?.sessionId,
            appendEcho: msg.params?._meta?.antigravity?.systemPrompt?.append,
          }
        }) + "\\n");
        return;
      }
      if (msg.method === "session/fork") {
        const sid = msg.params?.sessionId;
        const forkMeta = msg.params?._meta?.jetbrains?.air?.fork;
        const append = msg.params?._meta?.antigravity?.systemPrompt?.append;
        if (sid === "src-ok") {
          const messageId = forkMeta?.messageId;
          if (messageId === "bogus-step") {
            process.stdout.write(JSON.stringify({
              jsonrpc: "2.0",
              id: msg.id,
              error: { code: -32602, message: 'fork point message "bogus-step" is not a message of this agent' }
            }) + "\\n");
            return;
          }
          process.stdout.write(JSON.stringify({
            jsonrpc: "2.0",
            id: msg.id,
            result: {
              sessionId: messageId ? "forked-at-" + messageId : "forked-1",
              appendEcho: append,
              configOptions: [{ id: "mode", category: "mode", type: "select", currentValue: "default" }]
            }
          }) + "\\n");
          return;
        }
        if (sid === "src-same") {
          process.stdout.write(JSON.stringify({
            jsonrpc: "2.0",
            id: msg.id,
            result: { sessionId: "src-same" }
          }) + "\\n");
          return;
        }
        if (sid === "src-empty") {
          process.stdout.write(JSON.stringify({
            jsonrpc: "2.0",
            id: msg.id,
            result: { sessionId: "" }
          }) + "\\n");
          return;
        }
        process.stdout.write(JSON.stringify({
          jsonrpc: "2.0",
          id: msg.id,
          error: { code: -32002, message: "Session not found: " + sid }
        }) + "\\n");
        return;
      }
      if (msg.method === "session/close") {
        process.stderr.write("UNEXPECTED_CLOSE:" + msg.params?.sessionId + "\\n");
        process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: {} }) + "\\n");
      }
    });
  `;

  const client = new AgyAcpClient({
    binary: process.execPath,
    cwd: process.cwd(),
    spawnProcess: ((binary: string, args: string[], options: Parameters<typeof spawn>[2]) =>
      spawnMockAcpProcess(forkServerScript, binary, args, options)) as unknown as SpawnProcessFn,
  });

  try {
    await client.initialize();

    const listed = (await client.listSessions()) as { sessions?: unknown[] };
    assert.deepEqual(listed.sessions, []);
    assert.equal(
      isAcpAuthRequiredError(Object.assign(new Error("auth"), { code: ACP_AUTH_REQUIRED_CODE })),
      true,
    );
    assert.equal(isAcpAuthRequiredError(new Error("other")), false);

    const createdAppend = (await client.newSession({
      cwd: process.cwd(),
      systemPromptAppend: "SYS_NEW",
    })) as { sessionId: string; appendEcho?: string };
    assert.equal(createdAppend.appendEcho, "SYS_NEW");

    const resumedAppend = (await client.resumeSession({
      sessionId: "new-1",
      cwd: process.cwd(),
      systemPromptAppend: "SYS_RESUME",
    })) as { sessionId: string; appendEcho?: string };
    assert.equal(resumedAppend.appendEcho, "SYS_RESUME");

    const forked = await client.forkSession({ sessionId: "src-ok", cwd: process.cwd() });
    assert.equal(forked.sessionId, "forked-1");
    assert.equal(forked.configOptions?.[0]?.id, "mode");

    const perTurnForked = (await client.forkSession({
      sessionId: "src-ok",
      cwd: process.cwd(),
      messageId: "step-2",
      systemPromptAppend: "SYS_FORK",
    })) as { sessionId: string; appendEcho?: string };
    assert.equal(perTurnForked.sessionId, "forked-at-step-2");
    assert.equal(perTurnForked.appendEcho, "SYS_FORK");

    await assert.rejects(
      () =>
        client.forkSession({
          sessionId: "src-ok",
          cwd: process.cwd(),
          messageId: "bogus-step",
        }),
      (err: unknown) => isAcpInvalidParamsError(err),
    );

    await assert.rejects(
      () => client.forkSession({ sessionId: "src-same", cwd: process.cwd() }),
      /returned source sessionId/,
    );
    await assert.rejects(
      () => client.forkSession({ sessionId: "src-empty", cwd: process.cwd() }),
      /empty sessionId/,
    );
    await assert.rejects(
      () => client.forkSession({ sessionId: "src-missing", cwd: process.cwd() }),
      (err: unknown) => isAcpSessionNotFoundError(err),
    );
    assert.equal(client.stderrTail.includes("UNEXPECTED_CLOSE"), false);
  } finally {
    await client.dispose(100);
  }
});

test("AgyAcpClient terminates descendant process group when child exits unexpectedly without dispose", async (t) => {
  if (process.platform === "win32") {
    t.skip("POSIX process-group cleanup test");
    return;
  }

  const spawnGrandchildAndCrash = `
    const { spawn } = require("node:child_process");
    const readline = require("node:readline");
    const rl = readline.createInterface({ input: process.stdin });
    let childPid;
    rl.on("line", (line) => {
      if (!line.trim()) return;
      const msg = JSON.parse(line);
      if (msg.method === "initialize") {
        const helper = spawn(process.execPath, ["-e", "setInterval(() => {}, 10000)"], { stdio: "ignore" });
        childPid = helper.pid;
        process.stderr.write("GRANDCHILD_PID=" + childPid + "\\n");
        process.stdout.write(JSON.stringify({
          jsonrpc: "2.0",
          id: msg.id,
          result: { protocolVersion: 1, agentInfo: { name: "mock-agy", version: "1.5.28" } }
        }) + "\\n");
        setTimeout(() => process.exit(1), 30);
      }
    });
  `;

  const client = new AgyAcpClient({
    binary: process.execPath,
    cwd: process.cwd(),
    spawnProcess: ((binary: string, args: string[], options: Parameters<typeof spawn>[2]) =>
      spawnMockAcpProcess(
        spawnGrandchildAndCrash,
        binary,
        args,
        options,
      )) as unknown as SpawnProcessFn,
  });

  let grandchildPid: number | undefined;
  try {
    await client.initialize();
    const match = /GRANDCHILD_PID=(\d+)/.exec(client.stderrTail);
    grandchildPid = match ? Number(match[1]) : undefined;
    assert.ok(grandchildPid && Number.isInteger(grandchildPid), "expected grandchild pid");

    const deadline = Date.now() + 2_000;
    while (client.isAlive && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 20));
    }
    assert.equal(client.isAlive, false);

    let alive = true;
    const reapDeadline = Date.now() + 2_000;
    while (Date.now() < reapDeadline) {
      try {
        process.kill(grandchildPid, 0);
        await new Promise((r) => setTimeout(r, 20));
      } catch {
        alive = false;
        break;
      }
    }
    assert.equal(alive, false, "expected grandchild process to be terminated after leader crash");
  } finally {
    if (grandchildPid) {
      try {
        process.kill(grandchildPid, "SIGKILL");
      } catch {
        // Already exited.
      }
    }
    await client.dispose(50);
  }
});

test("AgyAcpClient prefers allow_once over allow_always on session/request_permission and falls back to allow_always", async () => {
  const permServerScript = `
    const readline = require("node:readline");
    const rl = readline.createInterface({ input: process.stdin });
    const pendingPrompts = new Map();
    let permSeq = 0;
    rl.on("line", (line) => {
      if (!line.trim()) return;
      const msg = JSON.parse(line);
      if (msg.method === "initialize") {
        process.stdout.write(JSON.stringify({
          jsonrpc: "2.0",
          id: msg.id,
          result: { protocolVersion: 1, agentInfo: { name: "mock-agy", version: "1.5.30" } }
        }) + "\\n");
        return;
      }
      if (msg.method === "session/new") {
        process.stdout.write(JSON.stringify({
          jsonrpc: "2.0",
          id: msg.id,
          result: { sessionId: "sess-perm" }
        }) + "\\n");
        return;
      }
      if (msg.method === "session/prompt") {
        const text = (msg.params?.prompt && msg.params.prompt[0] && msg.params.prompt[0].text) || "";
        const permId = "perm-" + (++permSeq);
        pendingPrompts.set(permId, { promptId: msg.id, sessionId: msg.params.sessionId });
        const options = text === "both"
          ? [
              { optionId: "allow_always", kind: "allow_always", name: "Always allow" },
              { optionId: "allow_once", kind: "allow_once", name: "Allow once" },
              { optionId: "reject_once", kind: "reject_once", name: "Deny" },
            ]
          : [
              { optionId: "allow_always", kind: "allow_always", name: "Always allow" },
              { optionId: "reject_once", kind: "reject_once", name: "Deny" },
            ];
        process.stdout.write(JSON.stringify({
          jsonrpc: "2.0",
          id: permId,
          method: "session/request_permission",
          params: {
            sessionId: msg.params.sessionId,
            toolCall: { toolCallId: "tc-" + permSeq, title: "mcp" },
            options,
          }
        }) + "\\n");
        return;
      }
      if (msg.id !== undefined && msg.method === undefined) {
        const pending = pendingPrompts.get(msg.id);
        if (!pending) return;
        pendingPrompts.delete(msg.id);
        const optionId = msg.result?.outcome?.optionId ?? msg.result?.outcome?.outcome ?? "";
        process.stdout.write(JSON.stringify({
          jsonrpc: "2.0",
          method: "session/update",
          params: {
            sessionId: pending.sessionId,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "selected:" + optionId } }
          }
        }) + "\\n");
        process.stdout.write(JSON.stringify({
          jsonrpc: "2.0",
          id: pending.promptId,
          result: { stopReason: "end_turn" }
        }) + "\\n");
      }
    });
  `;

  const client = new AgyAcpClient({
    binary: process.execPath,
    cwd: process.cwd(),
    spawnProcess: ((binary: string, args: string[], options: Parameters<typeof spawn>[2]) =>
      spawnMockAcpProcess(permServerScript, binary, args, options)) as unknown as SpawnProcessFn,
  });

  try {
    await client.initialize();
    const session = await client.newSession({ cwd: process.cwd() });

    const bothChunks: string[] = [];
    const bothRes = await client.prompt(session.sessionId, [{ type: "text", text: "both" }], {
      onUpdate: (u) => {
        const content = u.content as { text?: string } | undefined;
        if (content?.text) bothChunks.push(content.text);
      },
    });
    assert.equal(bothRes.stopReason, "end_turn");
    assert.deepEqual(bothChunks, ["selected:allow_once"]);

    const alwaysOnlyChunks: string[] = [];
    const alwaysOnlyRes = await client.prompt(
      session.sessionId,
      [{ type: "text", text: "always-only" }],
      {
        onUpdate: (u) => {
          const content = u.content as { text?: string } | undefined;
          if (content?.text) alwaysOnlyChunks.push(content.text);
        },
      },
    );
    assert.equal(alwaysOnlyRes.stopReason, "end_turn");
    assert.deepEqual(alwaysOnlyChunks, ["selected:allow_always"]);
  } finally {
    await client.dispose(100);
  }
});
