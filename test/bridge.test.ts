import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  auxToolsSystemPrompt,
  createToollessAgent,
  piToolsSystemPrompt,
  sweepDeadPiToolsAgents,
  TOOLLESS_SYSTEM_PROMPT,
} from "../src/bridge/agent-files.ts";
import {
  AgyPiBridge,
  type BridgeCallCancelReason,
  isDeclarableToolSchema,
  selectBridgedTools,
} from "../src/bridge/server.ts";
import {
  activateSkillParameters,
  handleActivateSkill,
  piPrivateSkills,
  type SkillLite,
} from "../src/bridge/skills.ts";
import { AgyTurnController } from "../src/provider/turn.ts";

test("selectBridgedTools separates pi vs native modes and strips hidden/wrapper tools", () => {
  const tools = [
    { name: "read", description: "Read file", parameters: {} },
    { name: "antigravity", description: "", parameters: {} },
    { name: "secret", description: "Hidden", parameters: {}, exposure: "hidden" },
    {
      name: "hindsight_recall",
      description: "MCP",
      parameters: {},
      sourceInfo: { path: "builtin:mcp" },
    },
  ];
  const active = ["read", "antigravity", "secret", "hindsight_recall"];

  assert.deepEqual(
    selectBridgedTools(tools, active, "pi").map((t) => t.name),
    ["read", "hindsight_recall"],
  );
  assert.deepEqual(selectBridgedTools(tools, active, "native"), []);
});

test("AgyPiBridge enforces token header, exposes tools/list + activate_skill, and resolves tools/call", async () => {
  const bridge = new AgyPiBridge("pi-test");
  bridge.requireToken("secret-token");
  bridge.setToolSource(() => [
    {
      name: "read",
      description: "Read file",
      parameters: { type: "object", properties: { path: { type: "string" } } },
    },
  ]);

  const skillDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-skill-"));
  const skillFile = path.join(skillDir, "SKILL.md");
  fs.writeFileSync(skillFile, "# Demo Skill\nRun step 1.\n");
  const skills: SkillLite[] = [
    { name: "demo", description: "Demo workflow", filePath: skillFile, baseDir: skillDir },
  ];
  bridge.setDynamicTools([
    {
      name: "activate_skill",
      description: "Activate skill",
      parameters: activateSkillParameters(skills),
      handler: (args) => handleActivateSkill(skills, args),
    },
  ]);
  bridge.refreshTools();

  const seenCalls: Array<{ id: string; tool: string }> = [];
  bridge.setOnCall((call) => {
    seenCalls.push({ id: call.id, tool: call.tool });
    return true;
  });

  await bridge.start();
  try {
    const url = bridge.url;
    assert.ok(url);

    const unauth = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }),
    });
    assert.equal(unauth.status, 403);

    const listRes = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json", "x-pi-bridge-token": "secret-token" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list" }),
    });
    const listJson = (await listRes.json()) as {
      result: { tools: Array<{ name: string; _meta?: Record<string, unknown> }> };
    };
    assert.deepEqual(listJson.result.tools.map((t) => t.name).sort(), [
      "pi__activate_skill",
      "pi__read",
    ]);
    for (const tool of listJson.result.tools) {
      assert.deepEqual(tool._meta, { "antigravity/alwaysLoad": true });
    }

    const revBefore = bridge.catalogRevision;
    assert.equal(bridge.mcpServerName, `${bridge.serverName}-r${revBefore}`);
    assert.equal(
      bridge.setTools([
        {
          name: "bash",
          description: "Run bash",
          parameters: { type: "object", properties: { command: { type: "string" } } },
        },
      ]),
      true,
    );
    assert.ok(bridge.catalogRevision > revBefore);
    assert.equal(bridge.mcpServerName, `${bridge.serverName}-r${bridge.catalogRevision}`);
    // Identical canonical catalog leaves mcpServerName untouched.
    assert.equal(
      bridge.setTools([
        {
          name: "bash",
          description: "Run bash",
          parameters: { type: "object", properties: { command: { type: "string" } } },
        },
      ]),
      false,
    );
    assert.equal(bridge.mcpServerName, `${bridge.serverName}-r${bridge.catalogRevision}`);
    const updatedListRes = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json", "x-pi-bridge-token": "secret-token" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 21, method: "tools/list" }),
    });
    const updatedListJson = (await updatedListRes.json()) as {
      result: { tools: Array<{ name: string; _meta?: Record<string, unknown> }> };
    };
    assert.deepEqual(updatedListJson.result.tools.map((t) => t.name).sort(), [
      "pi__activate_skill",
      "pi__bash",
    ]);
    for (const tool of updatedListJson.result.tools) {
      assert.deepEqual(tool._meta, { "antigravity/alwaysLoad": true });
    }
    // Restore original tool source before testing pi__read call below.
    assert.equal(bridge.refreshTools(), true);

    const deleteUnauth = await fetch(url, { method: "DELETE" });
    assert.equal(deleteUnauth.status, 403);
    const deleteAuth = await fetch(url, {
      method: "DELETE",
      headers: { "x-pi-bridge-token": "secret-token" },
    });
    assert.equal(deleteAuth.status, 204);

    const skillRes = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json", "x-pi-bridge-token": "secret-token" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 3,
        method: "tools/call",
        params: { name: "pi__activate_skill", arguments: { name: "demo" } },
      }),
    });
    const skillJson = (await skillRes.json()) as {
      result: { content: Array<{ text: string }> };
    };
    const skillText = skillJson.result.content[0]?.text ?? "";
    assert.match(
      skillText,
      new RegExp(`^Skill file: ${skillFile.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`),
    );
    assert.match(skillText, /# Demo Skill/);

    const callPromise = fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json", "x-pi-bridge-token": "secret-token" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 4,
        method: "tools/call",
        params: { name: "pi__read", arguments: { path: "foo.txt" } },
      }),
    });

    while (seenCalls.length === 0) {
      await new Promise((r) => setTimeout(r, 10));
    }
    assert.deepEqual(bridge.pendingCallIds, [seenCalls[0].id]);
    assert.equal(
      bridge.resolveCall(seenCalls[0].id, {
        content: [{ type: "text", text: "file body" }],
        isError: false,
      }),
      true,
    );

    const callRes = await callPromise;
    const callJson = (await callRes.json()) as { result: { content: Array<{ text: string }> } };
    assert.equal(callJson.result.content[0]?.text, "file body");

    // cancelPendingCalls resolves in-flight HTTP calls with isError: true and flushResponses awaits delivery.
    seenCalls.length = 0;
    const cancelledCallPromise = fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json", "x-pi-bridge-token": "secret-token" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 5,
        method: "tools/call",
        params: { name: "pi__read", arguments: { path: "bar.txt" } },
      }),
    });
    while (seenCalls.length === 0) {
      await new Promise((r) => setTimeout(r, 10));
    }
    assert.equal(bridge.cancelPendingCalls("interrupted by test"), 1);
    await bridge.flushResponses();
    const cancelledRes = await cancelledCallPromise;
    const cancelledJson = (await cancelledRes.json()) as {
      result: { isError: boolean; content: Array<{ text: string }> };
    };
    assert.equal(cancelledJson.result.isError, true);
    assert.equal(cancelledJson.result.content[0]?.text, "interrupted by test");
  } finally {
    await bridge.close();
    fs.rmSync(skillDir, { recursive: true, force: true });
  }
});

test("toolless agent files, system prompt builders, and dead agent sweeping stay clean", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-files-"));
  const agentsDir = path.join(tmpDir, "agents");

  try {
    const stdAgent = createToollessAgent({ agentsDir });
    await stdAgent.write();
    assert.equal(stdAgent.agentFile.endsWith(`${path.sep}agent.md`), true);
    const stdContent = fs.readFileSync(stdAgent.agentFile, "utf-8");
    const match = /^---\n([\s\S]*?)\n---/.exec(stdContent);
    assert.ok(match);
    const frontmatter = JSON.parse(match[1]) as Record<string, unknown>;
    assert.deepEqual(Object.keys(frontmatter).sort(), [
      "description",
      "mainAgent",
      "name",
      "subagent",
      "tools",
    ]);
    assert.equal(frontmatter.mainAgent, true);
    assert.equal(frontmatter.subagent, false);
    assert.deepEqual(frontmatter.tools, []);
    assert.match(stdContent, /Follow the session system prompt and instructions/);

    assert.match(piToolsSystemPrompt("pi-abc"), /MCP server pi-abc/);
    assert.match(piToolsSystemPrompt("pi-abc"), /Multimodal outputs from bridged Pi tools/);
    assert.match(auxToolsSystemPrompt("pi-aux-123"), /MCP server pi-aux-123/);
    assert.match(
      auxToolsSystemPrompt("pi-aux-123"),
      /Do not attempt to invoke any tools outside this MCP server/,
    );
    assert.match(TOOLLESS_SYSTEM_PROMPT, /Do not attempt to invoke tools/);

    const deadAgent = path.join(agentsDir, "pi-tools-999999-11111111");
    fs.mkdirSync(deadAgent, { recursive: true });
    fs.writeFileSync(path.join(deadAgent, "agent.md"), "stale");

    const deadEphemeralAgent = path.join(agentsDir, "pi-ephemeral-999999-22222222");
    fs.mkdirSync(deadEphemeralAgent, { recursive: true });
    fs.writeFileSync(path.join(deadEphemeralAgent, "agent.md"), "stale");

    const deadAuxAgent = path.join(agentsDir, "pi-aux-999999-33333333");
    fs.mkdirSync(deadAuxAgent, { recursive: true });
    fs.writeFileSync(path.join(deadAuxAgent, "agent.md"), "stale");

    await sweepDeadPiToolsAgents({
      agentsRoot: agentsDir,
      isPidDead: (pid) => pid === 999999,
    });
    assert.equal(fs.existsSync(deadAgent), false);
    assert.equal(fs.existsSync(deadEphemeralAgent), false);
    assert.equal(fs.existsSync(deadAuxAgent), false);
    assert.equal(fs.existsSync(stdAgent.agentDir), true);
    await stdAgent.remove();

    const skills = piPrivateSkills(
      [
        {
          name: "shared",
          description: "shared",
          filePath: path.join(tmpDir, ".agents", "skills", "shared", "SKILL.md"),
          baseDir: path.join(tmpDir, ".agents", "skills", "shared"),
        },
        {
          name: "proj",
          description: "proj",
          filePath: path.join(tmpDir, ".pi", "skills", "proj", "SKILL.md"),
          baseDir: path.join(tmpDir, ".pi", "skills", "proj"),
        },
      ],
      tmpDir,
    );
    assert.deepEqual(
      skills.map((s) => s.name),
      ["proj"],
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("AgyPiBridge honors custom callIdPrefix", async () => {
  const bridge = new AgyPiBridge("pi-aux-prefix", 5_000, "pi-aux-prefix");
  bridge.setToolSource(() => [{ name: "watchdog_warn", description: "Warn", parameters: {} }]);
  bridge.refreshTools();
  const seenIds: string[] = [];
  bridge.setOnCall((call) => {
    seenIds.push(call.id);
    return true;
  });
  await bridge.start();
  try {
    const url = bridge.url;
    assert.ok(url);
    const pending = fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "tools/call",
        params: { name: "pi__watchdog_warn", arguments: { summary: "x" } },
      }),
    });
    while (seenIds.length === 0) {
      await new Promise((r) => setTimeout(r, 10));
    }
    assert.match(seenIds[0] ?? "", /^pi-aux-prefix-\d+$/);
    bridge.resolveCall(seenIds[0]!, { content: "ok", isError: false });
    const res = await pending;
    assert.equal(res.status, 200);
  } finally {
    await bridge.close();
  }
});

test("AgyPiBridge returns HTTP 202 for JSON-RPC notifications and excludes SKILL.md from resource counts", async () => {
  const bridge = new AgyPiBridge("pi-notif-test");
  await bridge.start();
  const skillDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-skill-count-"));
  try {
    const notifRes = await fetch(bridge.url!, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ jsonrpc: "2.0", method: "notifications/roots/list_changed" }),
    });
    assert.equal(notifRes.status, 202);
    assert.equal(await notifRes.text(), "");

    const reqRes = await fetch(bridge.url!, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 9, method: "unknown/method" }),
    });
    assert.equal(reqRes.status, 200);
    const reqJson = (await reqRes.json()) as { error?: { code?: number } };
    assert.equal(reqJson.error?.code, -32601);

    // 20 resources + SKILL.md (which sorts near the end) -> exact 20 listed, NO phantom +1 entry.
    const skill20 = path.join(skillDir, "exact-20");
    fs.mkdirSync(skill20, { recursive: true });
    fs.writeFileSync(path.join(skill20, "SKILL.md"), "# Skill 20\n");
    for (let i = 1; i <= 20; i += 1) {
      fs.writeFileSync(path.join(skill20, `A_${String(i).padStart(2, "0")}.txt`), "x");
    }
    const res20 = await handleActivateSkill(
      [
        {
          name: "exact-20",
          description: "s",
          filePath: path.join(skill20, "SKILL.md"),
          baseDir: skill20,
        },
      ],
      { name: "exact-20" },
    );
    assert.equal(res20.isError, false);
    assert.equal(res20.content.includes("more entries"), false);

    // 21 resources + SKILL.md -> "+1 more entries".
    fs.writeFileSync(path.join(skill20, "A_21.txt"), "x");
    const res21 = await handleActivateSkill(
      [
        {
          name: "exact-20",
          description: "s",
          filePath: path.join(skill20, "SKILL.md"),
          baseDir: skill20,
        },
      ],
      { name: "exact-20" },
    );
    assert.equal(res21.isError, false);
    assert.match(res21.content, /\+1 more entries/);
  } finally {
    await bridge.close();
    fs.rmSync(skillDir, { recursive: true, force: true });
  }
});

test("isDeclarableToolSchema filters undeclarable schema property names from selectBridgedTools and AgyPiBridge", async () => {
  assert.equal(
    isDeclarableToolSchema({
      type: "object",
      properties: {
        query_1: { type: "string", enum: ["$badKey", "ok"] },
        "nested.param-name": { type: "number", default: { $literal: 1 } },
      },
    }),
    true,
  );
  assert.equal(
    isDeclarableToolSchema({
      type: "object",
      properties: {
        $vectorSearch: { type: "object" },
      },
    }),
    false,
  );
  assert.equal(
    isDeclarableToolSchema({
      type: "object",
      properties: {
        filter: {
          type: "object",
          properties: {
            "StartTime<": { type: "string" },
          },
        },
      },
    }),
    false,
  );

  const validTool = {
    name: "valid_tool",
    description: "Valid",
    parameters: {
      type: "object",
      properties: {
        "field.name-1": { type: "string", examples: ["$ignored"] },
      },
    },
  };
  const invalidTool = {
    name: "bad_tool",
    description: "Bad",
    parameters: {
      type: "object",
      properties: {
        $vectorSearch: { type: "string" },
      },
    },
  };

  assert.deepEqual(
    selectBridgedTools([validTool, invalidTool], ["valid_tool", "bad_tool"], "pi").map(
      (t) => t.name,
    ),
    ["valid_tool"],
  );

  const bridge = new AgyPiBridge("pi-schema-guard");
  bridge.setTools([validTool, invalidTool]);
  await bridge.start();
  try {
    const res = await fetch(bridge.url!, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }),
    });
    const json = (await res.json()) as { result: { tools: Array<{ name: string }> } };
    assert.deepEqual(
      json.result.tools.map((t) => t.name),
      ["pi__valid_tool"],
    );
  } finally {
    await bridge.close();
  }
});

test("AgyPiBridge.close flushes pending tool responses and closes keep-alive connections immediately", async () => {
  const bridge = new AgyPiBridge("pi-close-fast");
  bridge.setTools([{ name: "read", description: "Read", parameters: {} }]);
  const seenIds: string[] = [];
  bridge.setOnCall((call) => {
    seenIds.push(call.id);
    return true;
  });
  await bridge.start();
  const url = bridge.url!;

  const pendingReq = fetch(url, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: { name: "pi__read", arguments: { path: "a.txt" } },
    }),
  });
  while (seenIds.length === 0) {
    await new Promise((r) => setTimeout(r, 5));
  }

  const startedAt = Date.now();
  await bridge.close();
  const elapsedMs = Date.now() - startedAt;
  assert.ok(elapsedMs < 500, `expected bridge.close() to finish quickly, took ${elapsedMs}ms`);

  const res = await pendingReq;
  assert.equal(res.status, 200);
  const body = (await res.json()) as {
    result: { content: Array<{ text: string }>; isError: boolean };
  };
  assert.equal(body.result.isError, true);
  assert.match(body.result.content[0]?.text ?? "", /shut down/);
});

test("AgyPiBridge supports custom rejection strings and fires onCallCancelled only for disconnect, cancelled, and timeout", async () => {
  const bridge = new AgyPiBridge("pi-cancel-events");
  bridge.setTools([{ name: "bash", description: "Bash", parameters: {} }]);

  const seenCalls: string[] = [];
  const cancelledEvents: Array<{ callId: string; reason: BridgeCallCancelReason }> = [];
  let rejectNextWith: string | undefined;

  bridge.setOnCall((call) => {
    if (rejectNextWith !== undefined) {
      return rejectNextWith;
    }
    seenCalls.push(call.id);
    return true;
  });
  bridge.setOnCallCancelled((callId, reason) => {
    cancelledEvents.push({ callId, reason });
  });

  await bridge.start();
  const url = bridge.url!;
  try {
    // 1. Custom rejection string skips pending tracking and never triggers onCallCancelled.
    rejectNextWith = "antigravity: custom busy rejection";
    const rejectedRes = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 101,
        method: "tools/call",
        params: { name: "pi__bash", arguments: { command: "echo skip" } },
      }),
    });
    const rejectedBody = (await rejectedRes.json()) as {
      result: { content: Array<{ text: string }>; isError: boolean };
    };
    assert.equal(rejectedBody.result.isError, true);
    assert.equal(rejectedBody.result.content[0]?.text, "antigravity: custom busy rejection");
    assert.deepEqual(bridge.pendingCallIds, []);
    assert.deepEqual(seenCalls, []);
    assert.deepEqual(cancelledEvents, []);

    rejectNextWith = undefined;

    // 2. notifications/cancelled triggers reason "cancelled".
    const callCancelledPromise = fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 102,
        method: "tools/call",
        params: { name: "pi__bash", arguments: { command: "sleep 1" } },
      }),
    });
    while (seenCalls.length < 1) {
      await new Promise((r) => setTimeout(r, 5));
    }
    const rpcCancelledId = seenCalls[0]!;
    const cancelNotifRes = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        method: "notifications/cancelled",
        params: { requestId: 102 },
      }),
    });
    assert.equal(cancelNotifRes.status, 202);
    const cancelledResp = await callCancelledPromise;
    assert.equal(cancelledResp.status, 200);
    assert.deepEqual(cancelledEvents, [{ callId: rpcCancelledId, reason: "cancelled" }]);

    // 3. HTTP socket destroy mid-call triggers reason "disconnect".
    await new Promise<void>((resolve, reject) => {
      const parsed = new URL(url);
      const req = http.request(
        {
          hostname: parsed.hostname,
          port: Number(parsed.port),
          path: parsed.pathname,
          method: "POST",
          headers: { "content-type": "application/json" },
        },
        () => {},
      );
      req.on("error", () => {
        // Expected socket hang up when destroyed by client.
      });
      req.write(
        JSON.stringify({
          jsonrpc: "2.0",
          id: 103,
          method: "tools/call",
          params: { name: "pi__bash", arguments: { command: "sleep 10" } },
        }),
      );
      req.end();

      const deadline = Date.now() + 2_000;
      const poll = () => {
        if (seenCalls.length >= 2) {
          req.destroy();
          const checkCancelled = () => {
            if (cancelledEvents.length >= 2) {
              resolve();
              return;
            }
            if (Date.now() > deadline) {
              reject(new Error("timed out waiting for disconnect cancellation"));
              return;
            }
            setTimeout(checkCancelled, 5);
          };
          checkCancelled();
          return;
        }
        if (Date.now() > deadline) {
          reject(new Error("timed out waiting for disconnected call arrival"));
          return;
        }
        setTimeout(poll, 5);
      };
      poll();
    });
    const disconnectedCallId = seenCalls[1]!;
    assert.deepEqual(cancelledEvents, [
      { callId: rpcCancelledId, reason: "cancelled" },
      { callId: disconnectedCallId, reason: "disconnect" },
    ]);
    assert.deepEqual(bridge.pendingCallIds, []);

    // 4. resolveCall and cancelPendingCalls must NOT trigger onCallCancelled.
    const resolvePromise = fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 104,
        method: "tools/call",
        params: { name: "pi__bash", arguments: { command: "echo ok" } },
      }),
    });
    const manualCancelPromise = fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 105,
        method: "tools/call",
        params: { name: "pi__bash", arguments: { command: "echo cancel" } },
      }),
    });
    while (seenCalls.length < 4) {
      await new Promise((r) => setTimeout(r, 5));
    }
    assert.equal(bridge.resolveCall(seenCalls[2]!, { content: "done", isError: false }), true);
    bridge.cancelPendingCalls("manual flush");
    await Promise.all([resolvePromise, manualCancelPromise]);
    assert.equal(cancelledEvents.length, 2);
  } finally {
    await bridge.close();
  }

  // 5. Bridge callTimeoutMs triggers reason "timeout".
  const timeoutBridge = new AgyPiBridge("pi-cancel-timeout", 40);
  timeoutBridge.setTools([{ name: "bash", description: "Bash", parameters: {} }]);
  const timeoutCancelled: Array<{ callId: string; reason: BridgeCallCancelReason }> = [];
  const timeoutSeen: string[] = [];
  timeoutBridge.setOnCall((call) => {
    timeoutSeen.push(call.id);
    return true;
  });
  timeoutBridge.setOnCallCancelled((callId, reason) => {
    timeoutCancelled.push({ callId, reason });
  });
  await timeoutBridge.start();
  try {
    const res = await fetch(timeoutBridge.url!, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 106,
        method: "tools/call",
        params: { name: "pi__bash", arguments: { command: "slow" } },
      }),
    });
    assert.equal(res.status, 200);
    const body = (await res.json()) as { result: { isError: boolean } };
    assert.equal(body.result.isError, true);
    assert.deepEqual(timeoutCancelled, [{ callId: timeoutSeen[0]!, reason: "timeout" }]);
  } finally {
    await timeoutBridge.close();
  }
});

test("abort during a tool wave stops delivery before the next queued call", async () => {
  const controller = new AgyTurnController();
  const ac = new AbortController();
  for (const callId of ["first", "second"]) {
    controller.pushActivity({ type: "bridge_call", callId, name: "bash", args: {} });
  }
  const seen: string[] = [];
  const wave = await controller.drainWave(
    (activity) => {
      if (activity.type === "bridge_call") seen.push(activity.callId);
      ac.abort();
    },
    { signal: ac.signal },
  );
  assert.equal(wave.wave, "aborted");
  assert.deepEqual(seen, ["first"]);
});

test("AgyTurnController.dropBridgeCall removes queued bridge_call before drain and ignores drained or missing calls", async () => {
  const controller = new AgyTurnController();
  controller.pushActivity({
    type: "bridge_call",
    callId: "call-1",
    name: "bash",
    args: { command: "pwd" },
  });
  controller.pushActivity({ type: "text_delta", text: "after" });
  controller.pushActivity({
    type: "bridge_call",
    callId: "call-2",
    name: "read",
    args: { path: "README.md" },
  });

  assert.equal(controller.dropBridgeCall("missing"), false);
  assert.equal(controller.dropBridgeCall("call-1"), true);
  assert.equal(controller.dropBridgeCall("call-1"), false);

  const drained: string[] = [];
  const wave = await controller.drainWave(async (activity) => {
    if (activity.type === "bridge_call") {
      drained.push(`bridge:${activity.callId}`);
    } else if (activity.type === "text_delta") {
      drained.push(`text:${activity.text}`);
    }
  });
  assert.equal(wave.wave, "tool_wave");
  assert.deepEqual(drained, ["text:after", "bridge:call-2"]);
  // Once call-2 has been drained out of the queue, dropBridgeCall returns false.
  assert.equal(controller.dropBridgeCall("call-2"), false);
});
