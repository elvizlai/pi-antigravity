import type { Api, Model, TranscriptContext } from "@earendil-works/pi-ai";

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
