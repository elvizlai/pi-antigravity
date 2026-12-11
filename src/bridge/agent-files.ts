import { randomUUID } from "node:crypto";
import { mkdir, readdir, rm, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import type { PiToolInfo } from "./server.ts";

const TOOLLESS_AGENT_DESCRIPTION =
  "Run Pi ACP sessions with agy built-in tools disabled (`tools: []`); per-session instructions come via `_meta.antigravity.systemPrompt.append`.";
const TOOLLESS_AGENT_BODY = "# System Prompt\n\nFollow the session system prompt and instructions.";

export function piToolsSystemPrompt(serverName: string): string {
  return [
    "You are the agent for the current Pi coding session. Complete the user request using Pi tools.",
    `Your tools are provided by the MCP server ${serverName}. Use the exact MCP tool names and schemas it exposes.`,
    "Relayed Pi instructions refer to tools by their Pi names; match them to the tools exposed by this bridge.",
    "Use the Pi bridge for file access, editing, commands, web access, skills, and other work. Pi handles tool execution, permissions, and tool results.",
    "Multimodal outputs from bridged Pi tools (such as read on image, PDF, audio, or video files) are delivered inline as attachments immediately after the tool call completes; inspect the attached media directly without re-calling the tool.",
    "Pi background work belongs to Pi tools; use the bridged tools to inspect or manage it.",
  ].join("\n\n");
}

export function auxToolsSystemPrompt(serverName: string): string {
  return [
    "You are completing a standalone auxiliary Pi task (such as a read-only review, arbiter decision, or scoped subagent request).",
    `Your only tools are provided by the MCP server ${serverName}. Use the exact MCP tool names and schemas it exposes.`,
    "Instructions in the prompt may refer to tools by their Pi names; match them to the corresponding bridged tools exposed by this server.",
    "Do not attempt to invoke any tools outside this MCP server.",
  ].join("\n\n");
}

export const TOOLLESS_SYSTEM_PROMPT =
  "Follow the instructions in the prompt directly. Do not attempt to invoke tools.";

export interface PiToolsAgentOptions {
  /** Override the agent file directory (defaults to `~/.gemini/config/agents`). */
  agentsDir?: string;
  /** Override the generated agent name (defaults to `pi-tools-<pid>-<uuid>`). */
  agentName?: string;
}

export interface PiToolsAgentHandle {
  agentName: string;
  agentDir: string;
  agentFile: string;
  write(): Promise<void>;
  remove(): Promise<void>;
}

const PI_TOOLS_AGENT_PATTERN = /^pi-(?:tools|ephemeral|aux)-(\d+)-/i;

function defaultIsPidDead(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0 || pid === process.pid) return false;
  try {
    process.kill(pid, 0);
    return false;
  } catch (err) {
    return (err as NodeJS.ErrnoException)?.code === "ESRCH";
  }
}

/**
 * Create a static toolless `agy --agent` definition (`~/.gemini/config/agents/<name>/agent.md`)
 * disabling `agy` built-in tools (`tools: []`). Role and MCP bridge instructions are supplied
 * per-session via ACP `_meta.antigravity.systemPrompt.append`.
 */
export function createToollessAgent(options?: PiToolsAgentOptions): PiToolsAgentHandle {
  const agentName = options?.agentName ?? `pi-tools-${process.pid}-${randomUUID()}`;
  const agentsDir = options?.agentsDir ?? path.join(homedir(), ".gemini", "config", "agents");
  const agentDir = path.join(agentsDir, agentName);
  const agentFile = path.join(agentDir, "agent.md");
  const definition = {
    name: agentName,
    description: TOOLLESS_AGENT_DESCRIPTION,
    mainAgent: true,
    subagent: false,
    tools: [],
  };
  const content = `---\n${JSON.stringify(definition, null, 2)}\n---\n\n${TOOLLESS_AGENT_BODY}\n`;

  return {
    agentName,
    agentDir,
    agentFile,
    async write(): Promise<void> {
      await mkdir(agentDir, { recursive: true, mode: 0o700 });
      await writeFile(agentFile, content, { mode: 0o600 });
    },
    async remove(): Promise<void> {
      await rm(agentDir, { recursive: true, force: true });
    },
  };
}

/**
 * Best-effort cleanup of stale `pi-tools-<pid>-*` custom agent directories left
 * behind by terminated Pi processes under `~/.gemini/config/agents`.
 */
export async function sweepDeadPiToolsAgents(options?: {
  agentsRoot?: string;
  isPidDead?: (pid: number) => boolean;
}): Promise<void> {
  const agentsRoot = options?.agentsRoot ?? path.join(homedir(), ".gemini", "config", "agents");
  const isPidDead = options?.isPidDead ?? defaultIsPidDead;

  try {
    const entries = await readdir(agentsRoot);
    await Promise.all(
      entries.map(async (entry) => {
        const match = PI_TOOLS_AGENT_PATTERN.exec(entry);
        if (!match || !isPidDead(Number(match[1]))) return;
        await rm(path.join(agentsRoot, entry), { recursive: true, force: true }).catch(() => {});
      }),
    );
  } catch {
    // Missing or unreadable agents directory is non-fatal.
  }
}

export const HINDSIGHT_DISABLE_HOOKS_ENV = "HINDSIGHT_DISABLE_HOOKS";

const HOST_HINDSIGHT_TOOL_NAMES = new Set([
  "hindsight_search_pages",
  "hindsight_reflect",
  "hindsight_diagnose",
]);

/** True when the outer Pi host has already registered Hindsight memory tools. */
export function hasHostHindsightTools(tools: readonly Pick<PiToolInfo, "name">[]): boolean {
  return tools.some((tool) => HOST_HINDSIGHT_TOOL_NAMES.has(tool.name));
}

/**
 * Suppress `agy`'s own Hindsight `PreInvocation`/`Stop` hooks when outer Pi already
 * runs Hindsight, preventing duplicate prompt injection and double transcript retention.
 */
export function resolveAgyChildEnv(options: {
  hostHindsightActive?: boolean;
  env?: Record<string, string>;
  ambientEnv?: NodeJS.ProcessEnv;
}): Record<string, string> | undefined {
  if (!options.hostHindsightActive) return options.env;
  const ambient = options.ambientEnv ?? process.env;
  if (
    options.env?.[HINDSIGHT_DISABLE_HOOKS_ENV] !== undefined ||
    ambient[HINDSIGHT_DISABLE_HOOKS_ENV] !== undefined
  ) {
    return options.env;
  }
  return { [HINDSIGHT_DISABLE_HOOKS_ENV]: "1", ...options.env };
}
