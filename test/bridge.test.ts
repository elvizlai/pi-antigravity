import assert from "node:assert/strict";
import fs from "node:fs";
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
import { AgyPiBridge, isDeclarableToolSchema, selectBridgedTools } from "../src/bridge/server.ts";
import {
  activateSkillParameters,
  handleActivateSkill,
  piPrivateSkills,
  type SkillLite,
} from "../src/bridge/skills.ts";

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
