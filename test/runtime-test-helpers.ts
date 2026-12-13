import type { Api, Model, TranscriptContext } from "@earendil-works/pi-ai";
import { AgyPiBridge, type BridgeToolDef } from "../src/bridge/server.ts";
import type { AgyAcpClientLike } from "../src/provider/runtime.ts";

export function testModel(): Model<Api> {
  return {
    id: "gemini-4-hydrogen",
    name: "Gemini 4 Hydrogen",
    api: "antigravity-acp",
    provider: "antigravity",
    baseUrl: "acp://agy",
    reasoning: true,
    input: ["text", "image"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 1_000_000,
    maxTokens: 65_536,
  };
}

export function makeTranscript(messages: unknown[]): TranscriptContext {
  return { messages } as unknown as TranscriptContext;
}

export const stubCheckBinary = async () => ({ binary: "agy", version: "1.5.28" });

export function createMockAcpClient(
  overrides: Partial<AgyAcpClientLike> & { sessionId?: string; onDispose?: () => void } = {},
): AgyAcpClientLike {
  const sid = overrides.sessionId ?? "sess-1";
  const onDispose = overrides.onDispose;
  let alive = true;
  const base: AgyAcpClientLike = {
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
      return { sessionId: sid };
    },
    async resumeSession(opts) {
      return { sessionId: opts.sessionId };
    },
    async forkSession() {
      throw new Error("Fork unavailable");
    },
    async setConfigOption() {
      return {};
    },
    cancelSession() {},
    async closeSession() {},
    async prompt() {
      return { stopReason: "end_turn" };
    },
    async dispose() {
      alive = false;
      onDispose?.();
    },
  };
  const descs = Object.getOwnPropertyDescriptors(overrides);
  delete descs.onDispose;
  delete descs.sessionId;
  return Object.defineProperties(base, descs);
}

export async function startTestBridge(
  serverName: string,
  tools: BridgeToolDef[],
  token?: string,
): Promise<AgyPiBridge> {
  const bridge = new AgyPiBridge(serverName);
  if (token) bridge.requireToken(token);
  bridge.setToolSource(() => tools);
  bridge.refreshTools();
  await bridge.start();
  return bridge;
}

export async function callBridgeTool<T = unknown>(
  bridge: AgyPiBridge,
  name: string,
  args: Record<string, unknown> = {},
  options?: { token?: string; id?: number | string },
): Promise<T> {
  const res = await fetch(bridge.url!, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      ...(options?.token ? { "x-pi-bridge-token": options.token } : {}),
    },
    body: JSON.stringify({
      jsonrpc: "2.0",
      id: options?.id ?? 1,
      method: "tools/call",
      params: { name, arguments: args },
    }),
  });
  return (await res.json()) as T;
}
