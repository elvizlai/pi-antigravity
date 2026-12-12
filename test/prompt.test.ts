import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import type { TranscriptContext } from "@earendil-works/pi-ai";
import {
  buildOrphanedToolContinuationPrompt,
  buildSeededSessionPrompt,
  buildToolMediaContinuationPrompt,
  collectTurnToolResults,
  extractSystemPromptAppend,
  extractTrailingSystemPromptUpdate,
  extractTrailingUserPrompt,
  isContinuationAfterToolUse,
  MAX_AGY_PROMPT_BYTES,
  type OrphanedToolResult,
  prependSystemContext,
  sanitizeSurrogates,
  splitToolResultMedia,
} from "../src/provider/prompt.ts";
import {
  AGY_STATE_ENTRY_TYPE,
  parseAgyStateEntry,
  resolveAgyBranchState,
  resolveForkableParentAgyConversation,
  resolveInTurnBranchState,
  type SessionEntryLike,
} from "../src/provider/state.ts";

type AssistantMsg = Extract<TranscriptContext["messages"][number], { role: "assistant" }>;

function asTranscript(messages: TranscriptContext["messages"]): TranscriptContext["messages"] {
  return messages;
}

function assistantMsg(
  content: AssistantMsg["content"],
  stopReason: AssistantMsg["stopReason"] = "stop",
  timestamp = 2,
  extra: Partial<AssistantMsg> = {},
): AssistantMsg {
  return {
    role: "assistant" as const,
    content,
    api: "a",
    provider: "antigravity",
    model: "m",
    usage: {} as never,
    stopReason,
    timestamp,
    ...extra,
  };
}

function toolResMsg(toolCallId: string, toolName: string, text: string, timestamp = 2) {
  return {
    role: "toolResult" as const,
    toolCallId,
    toolName,
    content: [{ type: "text" as const, text }],
    isError: false,
    timestamp,
  };
}

function agyConvData(
  turns: number,
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    version: 1,
    kind: "conversation",
    sessionId: "pi-1",
    conversationId: "agy-1",
    cwd: "/work",
    turns,
    ...overrides,
  };
}

function agyCustomEntry(
  id: string,
  parentId: string | null | undefined,
  data: Record<string, unknown>,
) {
  return {
    type: "custom",
    id,
    ...(parentId !== undefined ? { parentId } : {}),
    customType: AGY_STATE_ENTRY_TYPE,
    data,
  };
}

test("Pi harness preserves system prompts and tool guidelines without duplicating the tool catalog", () => {
  const messages = asTranscript([
    {
      role: "system",
      content: "Base custom note.",
      sections: {
        preamble: "Custom system instruction.",
        tools: "Available tools:\n- bash\n- read",
        rules: "<rules>\n- Use bash\n</rules>",
        docs: "<docs>\nPi documentation\n</docs>",
        skills: "<available_skills>foo</available_skills>",
        model:
          "<model>\nYou are powered by the model Gemini 4 Neon (id: gemini-4-neon, provider: antigravity).\n</model>",
        cwd: "/tmp/work",
        customSection: "# Custom Rule\nFollow strict types.",
      },
      timestamp: 1,
    },
    { role: "system", content: "", sections: { hindsight: "Recall enabled." }, timestamp: 2 },
  ]);

  const append = extractSystemPromptAppend(messages);
  assert.equal(
    append,
    "Base custom note.\n\nCustom system instruction.\n\n<rules>\n- Use bash\n</rules>\n\n# Custom Rule\nFollow strict types.\n\nRecall enabled.",
  );
  for (const excluded of [
    "Available tools",
    "Pi documentation",
    "available_skills",
    "powered by the model",
    "/tmp/work",
  ]) {
    assert.equal(append?.includes(excluded), false);
  }
});

test("extractTrailingUserPrompt merges contiguous user turns, strips system messages, and caps UTF-8 bytes", () => {
  const messages = asTranscript([
    assistantMsg([], "stop", 1),
    { role: "user", content: "<memory>recalled context</memory>", timestamp: 2 },
    { role: "system", content: "mid notification", timestamp: 3 },
    {
      role: "user",
      content: [
        { type: "text", text: "actual user prompt" },
        { type: "image", data: "Zm9v", mimeType: "image/png" },
      ],
      timestamp: 4,
    },
  ]);

  assert.deepEqual(extractTrailingUserPrompt(messages, { allowImages: true }), [
    { type: "text", text: "<memory>recalled context</memory>\n\nactual user prompt" },
    { type: "image", data: "Zm9v", mimeType: "image/png" },
  ]);

  const textOnly = extractTrailingUserPrompt(messages, { allowImages: false });
  assert.equal(textOnly.length, 1);
  assert.equal(textOnly[0]?.type, "text");

  const huge = asTranscript([
    { role: "user", content: "prefix ".repeat(500), timestamp: 1 },
    { role: "user", content: "final question", timestamp: 2 },
  ]);
  const capped = extractTrailingUserPrompt(huge, { maxBytes: 200 });
  const totalBytes = capped.reduce(
    (sum, b) => sum + (b.type === "text" ? Buffer.byteLength(b.text, "utf8") : 0),
    0,
  );
  assert.ok(totalBytes <= 200);
  const last = capped.at(-1);
  assert.equal(last?.type === "text" && last.text.endsWith("final question"), true);
});

test("collectTurnToolResults gathers trailing matching tool results", () => {
  const results = collectTurnToolResults(
    asTranscript([
      assistantMsg([{ type: "toolCall", id: "c1", name: "read", arguments: {} }], "toolUse", 1),
      toolResMsg("c1", "read", "ok", 2),
      { role: "system", content: "ignored", timestamp: 3 },
    ]),
    new Set(["c1"]),
  );
  assert.equal(results.length, 1);
  assert.equal(results[0]?.callId, "c1");
});

test("isContinuationAfterToolUse distinguishes pure tool continuations from steered user turns", () => {
  const assistantTurn = assistantMsg(
    [
      { type: "toolCall" as const, id: "c1", name: "bash", arguments: {} },
      { type: "toolCall" as const, id: "c2", name: "edit", arguments: {} },
    ],
    "toolUse",
    1,
  );
  const toolResult1 = toolResMsg("c1", "bash", "ok1", 2);
  const toolResult2 = toolResMsg("c2", "edit", "ok2", 3);

  assert.equal(
    isContinuationAfterToolUse(asTranscript([{ role: "user", content: "hi", timestamp: 0 }])),
    false,
  );
  assert.equal(isContinuationAfterToolUse(asTranscript([assistantTurn, toolResult1])), true);
  assert.equal(
    isContinuationAfterToolUse(
      asTranscript([assistantTurn, toolResult1, { role: "system", content: "note", timestamp: 4 }]),
    ),
    true,
  );
  assert.equal(
    isContinuationAfterToolUse(
      asTranscript([
        assistantTurn,
        toolResult1,
        { role: "user", content: "参数上还有什么值得优化的吗？", timestamp: 4 },
      ]),
    ),
    false,
  );
  assert.equal(
    isContinuationAfterToolUse(
      asTranscript([
        assistantTurn,
        toolResult1,
        { role: "user", content: "参数上还有什么值得优化的吗？", timestamp: 4 },
        { role: "system", content: "trailing system", timestamp: 5 },
      ]),
    ),
    false,
  );
  assert.equal(
    isContinuationAfterToolUse(
      asTranscript([
        assistantTurn,
        toolResult1,
        {
          role: "user",
          content: [{ type: "image", data: "Zm9v", mimeType: "image/png" }],
          timestamp: 4,
        },
      ]),
    ),
    false,
  );
  assert.equal(
    isContinuationAfterToolUse(
      asTranscript([assistantTurn, toolResult1, { role: "user", content: "   \n ", timestamp: 4 }]),
    ),
    true,
  );

  const steeredTranscript = asTranscript([
    assistantTurn,
    toolResult1,
    toolResult2,
    { role: "system", content: "ignored", timestamp: 4 },
    { role: "user", content: "参数上还有什么值得优化的吗？", timestamp: 5 },
  ]);
  assert.equal(isContinuationAfterToolUse(steeredTranscript), false);
  assert.deepEqual(
    collectTurnToolResults(steeredTranscript, new Set(["c1", "c2"])).map((r) => r.callId),
    ["c1", "c2"],
  );
  assert.deepEqual(extractTrailingUserPrompt(steeredTranscript), [
    { type: "text", text: "参数上还有什么值得优化的吗？" },
  ]);
});

test("splitToolResultMedia and buildToolMediaContinuationPrompt handle text-only, vision, multimodal, caps, and steered prompts", () => {
  const textOnly = splitToolResultMedia({
    callId: "c-text",
    name: "read",
    content: [{ type: "text", text: "plain" }],
    isError: false,
  });
  assert.equal(textOnly.mediaBatch, undefined);
  assert.deepEqual(textOnly.mcpContent, [{ type: "text", text: "plain" }]);

  const vision = splitToolResultMedia(
    {
      callId: "c-img",
      name: "read",
      content: [
        { type: "text", text: "Read image file [image/jpeg]" },
        { type: "image", data: "Zm9v", mimeType: "image/jpeg" },
      ],
      isError: false,
    },
    { allowMedia: true, label: "s07/ep001/refs/suanian_face2.jpg" },
  );
  assert.equal(
    vision.mcpContent.some((b) => b.type === "image"),
    false,
  );
  assert.equal(vision.mcpContent.length, 2);
  assert.match(
    vision.mcpContent[1]?.type === "text" ? vision.mcpContent[1].text : "",
    /delivered inline in the immediate continuation message/,
  );
  assert.deepEqual(vision.mediaBatch, {
    callId: "c-img",
    name: "read",
    label: "s07/ep001/refs/suanian_face2.jpg",
    media: [
      {
        block: { type: "image", data: "Zm9v", mimeType: "image/jpeg" },
        mimeType: "image/jpeg",
        byteLength: 3,
        kind: "image",
      },
    ],
  });

  const omitted = splitToolResultMedia(
    {
      callId: "c-img",
      name: "read",
      content: [
        { type: "text", text: "Read image file [image/jpeg]" },
        { type: "image", data: "Zm9v", mimeType: "image/jpeg" },
      ],
      isError: false,
    },
    { allowMedia: false },
  );
  assert.equal(omitted.mediaBatch, undefined);
  assert.deepEqual(omitted.mcpContent, [
    { type: "text", text: "Read image file [image/jpeg]" },
    { type: "text", text: "(1 image(s) omitted — this agy request is text-only)" },
  ]);

  const pdfBlock = {
    type: "resource" as const,
    resource: { uri: "file:///tmp/spec.pdf", mimeType: "application/pdf", blob: "JVBERi0=" },
  };
  const wavBlock = { type: "audio" as const, data: "UklGRg==", mimeType: "audio/wav" };
  const mp4Block = {
    type: "resource" as const,
    resource: { uri: "file:///tmp/clip.mp4", mimeType: "video/mp4", blob: "AAAA" },
  };
  const read = {
    callId: "c-pdf",
    name: "read",
    content: [{ type: "text" as const, text: "Read PDF file [application/pdf] (5 B)" }],
    isError: false,
  };
  const stagedMedia = {
    block: pdfBlock,
    mimeType: "application/pdf",
    byteLength: 5,
    kind: "pdf" as const,
  };
  const stagedPdf = splitToolResultMedia(read, { label: "/tmp/spec.pdf", stagedMedia });
  assert.match(
    stagedPdf.mcpContent[1]?.type === "text" ? stagedPdf.mcpContent[1].text : "",
    /1 media attachment\(s\) \(application\/pdf\) delivered inline/,
  );

  const redacted = [{ type: "text" as const, text: "REDACTED" }];
  assert.deepEqual(splitToolResultMedia({ ...read, content: redacted }, { stagedMedia }), {
    mcpContent: redacted,
  });
  assert.equal(
    splitToolResultMedia({ ...read, isError: true }, { stagedMedia }).mediaBatch,
    undefined,
  );

  const omittedStaged = splitToolResultMedia(read, { allowMedia: false, stagedMedia });
  assert.equal(omittedStaged.mediaBatch, undefined);
  assert.deepEqual(omittedStaged.mcpContent, [
    { type: "text", text: "Read PDF file [application/pdf] (5 B)" },
    { type: "text", text: "(1 media attachment(s) omitted — this agy request is text-only)" },
  ]);

  const continuation = buildToolMediaContinuationPrompt(
    [
      vision.mediaBatch!,
      {
        callId: "c-img-2",
        name: "read",
        label: "grid.png",
        media: [
          {
            block: { type: "image", data: "YmFy", mimeType: "image/png" },
            mimeType: "image/png",
            byteLength: 3,
            kind: "image",
          },
        ],
      },
    ],
    [
      { type: "text", text: "also check lighting" },
      { type: "image", data: "dXNlcg==", mimeType: "image/webp" },
    ],
  );
  assert.equal(continuation[0]?.type, "text");
  const contText = continuation[0]?.type === "text" ? continuation[0].text : "";
  assert.match(contText, /1\. read \("s07\/ep001\/refs\/suanian_face2\.jpg"\) — image\/jpeg/);
  assert.match(contText, /2\. read \("grid\.png"\) — image\/png/);
  assert.match(contText, /also check lighting/);
  assert.deepEqual(continuation.slice(1), [
    { type: "image", data: "Zm9v", mimeType: "image/jpeg" },
    { type: "image", data: "YmFy", mimeType: "image/png" },
    { type: "image", data: "dXNlcg==", mimeType: "image/webp" },
  ]);

  const mixed = buildToolMediaContinuationPrompt(
    [
      stagedPdf.mediaBatch!,
      {
        callId: "c-wav",
        name: "read",
        label: "/tmp/beep.wav",
        media: [{ block: wavBlock, mimeType: "audio/wav", byteLength: 4, kind: "audio" }],
      },
      {
        callId: "c-mp4-too-big-item",
        name: "read",
        label: "/tmp/huge.mp4",
        media: [{ block: mp4Block, mimeType: "video/mp4", byteLength: 100, kind: "video" }],
      },
      {
        callId: "c-mp4-over-total",
        name: "read",
        label: "/tmp/second.mp4",
        media: [{ block: mp4Block, mimeType: "video/mp4", byteLength: 15, kind: "video" }],
      },
    ],
    [{ type: "image", data: "AAAAAAAAAAAAAAAA", mimeType: "image/png" }],
    { maxItemBytes: 50, maxTotalMediaBytes: 25 },
  );
  const mixedText = mixed[0]?.type === "text" ? mixed[0].text : "";
  assert.match(mixedText, /\[Bridged tool media result\(s\) attached in order:/);
  assert.match(mixedText, /1\. read \("\/tmp\/spec\.pdf"\) — application\/pdf/);
  assert.match(mixedText, /2\. read \("\/tmp\/beep\.wav"\) — audio\/wav/);
  assert.match(mixedText, /exceeds 20 MB per-file inline media limit/);
  assert.match(mixedText, /exceeds 30 MB per-prompt inline media limit/);
  assert.deepEqual(mixed.slice(1), [
    pdfBlock,
    wavBlock,
    { type: "image", data: "AAAAAAAAAAAAAAAA", mimeType: "image/png" },
  ]);
});

test("parseAgyStateEntry and resolveAgyBranchState enforce ownership, reset, compaction, and tree rewind", () => {
  const markerT1 = agyCustomEntry("m1", undefined, agyConvData(1, { conversationId: "acp-1" }));
  const markerT3 = agyCustomEntry("m3", undefined, agyConvData(3, { conversationId: "acp-1" }));

  assert.equal(parseAgyStateEntry({ version: 2 }), undefined);
  assert.equal(
    resolveAgyBranchState("pi-1", "/work", [
      { type: "session" },
      { type: "model_change" },
      { type: "message", message: { role: "user" } },
    ]).status,
    "none",
  );
  assert.deepEqual(
    resolveAgyBranchState("pi-1", "/work", [
      markerT1,
      { type: "usage" },
      { type: "model_change" },
      { type: "custom_message" },
      { type: "message", message: { role: "bashExecution" } },
      { type: "message", message: { role: "user" } },
    ]),
    { status: "active", state: markerT1.data as never },
  );
  assert.equal(resolveAgyBranchState("pi-fork", "/work", [markerT1]).status, "invalidated");
  assert.equal(resolveAgyBranchState("pi-1", "/other", [markerT1]).status, "invalidated");
  assert.equal(
    resolveAgyBranchState("pi-1", "/work", [
      markerT1,
      { type: "message", message: { role: "assistant" } },
      { type: "message", message: { role: "user" } },
    ]).status,
    "invalidated",
  );
  assert.equal(
    resolveAgyBranchState("pi-1", "/work", [
      markerT1,
      agyCustomEntry("r1", undefined, {
        version: 1,
        kind: "reset",
        sessionId: "pi-1",
        cwd: "/work",
      }),
    ]).status,
    "reset",
  );
  for (const invalidType of ["compaction", "branch_summary", "context_edit"]) {
    assert.equal(
      resolveAgyBranchState("pi-1", "/work", [markerT1, { type: invalidType }]).status,
      "invalidated",
    );
  }
  assert.equal(
    resolveAgyBranchState("pi-1", "/work", [markerT1], [markerT1, markerT3]).status,
    "invalidated",
  );
});

test("resolveInTurnBranchState allows trailing live-turn messages while enforcing reset, compaction, ownership, and tree rewind", () => {
  const markerT4 = agyCustomEntry("m4", undefined, agyConvData(4, { conversationId: "acp-1" }));
  const markerT5 = agyCustomEntry("m5", undefined, agyConvData(5, { conversationId: "acp-1" }));

  assert.equal(
    resolveInTurnBranchState("pi-1", "/work", [
      { type: "session" },
      { type: "model_change" },
      { type: "message", message: { role: "user" } },
      { type: "message", message: { role: "assistant" } },
      { type: "message", message: { role: "toolResult" } },
    ]),
    "ok",
  );

  assert.equal(
    resolveInTurnBranchState("pi-1", "/work", [
      markerT4,
      { type: "usage" },
      { type: "custom_message" },
      { type: "message", message: { role: "assistant" } },
      { type: "message", message: { role: "toolResult" } },
      { type: "custom_message" },
    ]),
    "ok",
  );

  assert.equal(
    resolveInTurnBranchState("pi-1", "/work", [
      markerT4,
      {
        type: "custom",
        customType: AGY_STATE_ENTRY_TYPE,
        data: { version: 1, kind: "reset", sessionId: "pi-1", cwd: "/work" },
      },
      { type: "message", message: { role: "user" } },
    ]),
    "reset",
  );

  for (const invalidType of ["compaction", "branch_summary", "context_edit"]) {
    assert.equal(
      resolveInTurnBranchState("pi-1", "/work", [
        markerT4,
        { type: invalidType },
        { type: "message", message: { role: "assistant" } },
      ]),
      "invalidated",
    );
  }
  assert.equal(resolveInTurnBranchState("pi-fork", "/work", [markerT4]), "invalidated");
  assert.equal(resolveInTurnBranchState("pi-1", "/other", [markerT4]), "invalidated");
  assert.equal(
    resolveInTurnBranchState(
      "pi-1",
      "/work",
      [markerT4, { type: "message", message: { role: "assistant" } }],
      [markerT4, markerT5],
    ),
    "invalidated",
  );
});

test("prependSystemContext and buildSeededSessionPrompt budget customSystemContext and trailingPrompt within maxBytes", () => {
  assert.equal(MAX_AGY_PROMPT_BYTES, 185_000);

  const prepended = prependSystemContext(
    [
      { type: "text", text: "LIVE_TAIL" },
      { type: "image", data: "Zm9v", mimeType: "image/png" },
    ],
    "SYS_PREFIX",
    64,
  );
  assert.equal(prepended.length, 2);
  assert.equal(prepended[0]?.type, "text");
  assert.equal(prepended[0]?.type === "text" ? prepended[0].text : "", "SYS_PREFIX\n\nLIVE_TAIL");

  const cappedPrepend = prependSystemContext(
    [{ type: "text", text: `${"a".repeat(200)} KEEP_END` }],
    "SYS_TOO_BIG",
    80,
  );
  const cappedPrependText = cappedPrepend[0]?.type === "text" ? cappedPrepend[0].text : "";
  assert.ok(Buffer.byteLength(cappedPrependText, "utf8") <= 80);
  assert.match(cappedPrependText, /KEEP_END$/);

  const transcriptWithBigHistory = asTranscript([
    { role: "user", content: `OLD_TURN ${"H".repeat(2_000)}`, timestamp: 1 },
    assistantMsg([{ type: "text", text: "RECENT_ASSISTANT_CONTEXT" }], "stop", 2),
    { role: "user", content: "LIVE_STEERING_NOTICE_COMPLETE", timestamp: 3 },
  ]);
  const seededBudgeted = buildSeededSessionPrompt(transcriptWithBigHistory, { maxBytes: 750 });
  const seededBudgetedText = seededBudgeted[0]?.type === "text" ? seededBudgeted[0].text : "";
  assert.ok(Buffer.byteLength(seededBudgetedText, "utf8") <= 750);
  assert.match(seededBudgetedText, /<\/conversation_history>/);
  assert.match(seededBudgetedText, /RECENT_ASSISTANT_CONTEXT/);
  assert.match(seededBudgetedText, /LIVE_STEERING_NOTICE_COMPLETE$/);
  assert.equal(seededBudgetedText.includes("OLD_TURN"), false);

  const imageContinuation = buildToolMediaContinuationPrompt([
    {
      callId: "c1",
      name: "read",
      label: "shot.png",
      media: [
        {
          block: { type: "image", data: "aW1n", mimeType: "image/png" },
          mimeType: "image/png",
          byteLength: 3,
          kind: "image",
        },
      ],
    },
  ]);
  const imageTranscript = asTranscript([
    { role: "user", content: "Implement feature X and inspect shot.png", timestamp: 1 },
    assistantMsg(
      [{ type: "toolCall", id: "c1", name: "read", arguments: { path: "shot.png" } }],
      "toolUse",
      2,
    ),
    toolResMsg("c1", "read", "Read image file [image/png]", 3),
  ]);
  const seededImg = buildSeededSessionPrompt(imageTranscript, {
    allowImages: true,
    trailingPrompt: imageContinuation,
  });
  assert.equal(seededImg.length, 2);
  const seededImgText = seededImg[0]?.type === "text" ? seededImg[0].text : "";
  assert.match(seededImgText, /Implement feature X and inspect shot\.png/);
  assert.match(seededImgText, /<\/conversation_history>/);
  assert.match(seededImgText, /1\. read \("shot\.png"\) — image\/png$/m);
  assert.deepEqual(seededImg[1], { type: "image", data: "aW1n", mimeType: "image/png" });

  const tightImg = buildSeededSessionPrompt(imageTranscript, {
    allowImages: true,
    maxBytes: 220,
    trailingPrompt: imageContinuation,
  });
  assert.equal(tightImg.length, 2);
  const tightImgText = tightImg[0]?.type === "text" ? tightImg[0].text : "";
  assert.ok(Buffer.byteLength(tightImgText, "utf8") <= 220);
  assert.match(tightImgText, /shot\.png/);
  assert.deepEqual(tightImg[1], { type: "image", data: "aW1n", mimeType: "image/png" });
});

test("buildSeededSessionPrompt preserves single-turn fast path and seeds post-compaction history within byte budget", () => {
  const singleTurn = asTranscript([
    { role: "system", content: "sys", timestamp: 0 },
    { role: "user", content: "Summarize this", timestamp: 1 },
  ]);
  assert.deepEqual(buildSeededSessionPrompt(singleTurn), extractTrailingUserPrompt(singleTurn));

  const log = `START\n${"测试".repeat(1800)}\nEND`;
  const postCompaction = asTranscript([
    { role: "system", content: "sys", timestamp: 0 },
    {
      role: "user",
      content:
        "The conversation history before this point was compacted into the following summary:\n\n<summary>\nGoal: fix auth\n</summary>",
      timestamp: 1,
    },
    { role: "user", content: "Check login.ts", timestamp: 2 },
    assistantMsg(
      [
        { type: "thinking", thinking: "secret internal thought" },
        { type: "text", text: "Reading login.ts now." },
        { type: "toolCall", id: "c1", name: "read", arguments: { path: "login.ts" } },
      ],
      "toolUse",
      3,
    ),
    toolResMsg("c1", "read", log, 4),
    {
      role: "user",
      content: [
        { type: "text", text: "Now inspect this screenshot" },
        { type: "image", data: "aW1n", mimeType: "image/png" },
      ],
      timestamp: 5,
    },
  ]);

  const seeded = buildSeededSessionPrompt(postCompaction, { allowImages: true });
  assert.equal(seeded.length, 2);
  const seededText = seeded[0]?.type === "text" ? seeded[0].text : "";
  assert.match(seededText, /<conversation_history>/);
  assert.match(seededText, /Goal: fix auth/);
  assert.match(seededText, /\[User\]:\nCheck login\.ts/);
  assert.match(seededText, /\[Assistant\]:\nReading login\.ts now\./);
  assert.match(seededText, /\[Assistant tool calls\]: read\(\{"path":"login\.ts"\}\)/);
  assert.ok(seededText.includes(`[Tool result (read)]:\n${log}`));
  assert.deepEqual(
    buildSeededSessionPrompt(postCompaction, { maxBytes: Buffer.byteLength(seededText) }),
    seeded,
  );
  assert.equal(seededText.includes("secret internal thought"), false);
  assert.match(seededText, /Now inspect this screenshot$/);
  assert.deepEqual(seeded[1], { type: "image", data: "aW1n", mimeType: "image/png" });

  const huge = asTranscript([
    {
      role: "user",
      content:
        "The conversation history before this point was compacted into the following summary:\n\n<summary>\nCHECKPOINT_KEEP\n</summary>",
      timestamp: 1,
    },
    { role: "user", content: `OLD_TURN_DROP ${"x".repeat(400)}`, timestamp: 2 },
    { role: "user", content: "NEWEST_KEPT_TURN", timestamp: 3 },
    assistantMsg([{ type: "text", text: "LATEST_REPLY" }], "stop", 4),
    { role: "user", content: "LIVE_USER_QUESTION", timestamp: 5 },
  ]);
  const capped = buildSeededSessionPrompt(huge, { maxBytes: 700 });
  const cappedText = capped[0]?.type === "text" ? capped[0].text : "";
  assert.ok(Buffer.byteLength(cappedText, "utf8") <= 700);
  assert.match(cappedText, /CHECKPOINT_KEEP/);
  assert.match(cappedText, /\[\.\.\.earlier turns omitted\.\.\.\]/);
  assert.match(cappedText, /LATEST_REPLY/);
  assert.match(cappedText, /LIVE_USER_QUESTION/);
  assert.equal(cappedText.includes("OLD_TURN_DROP"), false);
});

test("leading slash commands keep block 0 untouched and move custom context/history to block 1", () => {
  assert.deepEqual(
    prependSystemContext(
      [
        { type: "text", text: "  /plan build auth" },
        { type: "image", data: "Zm9v", mimeType: "image/png" },
      ],
      "SYS_CONTEXT",
    ),
    [
      { type: "text", text: "  /plan build auth" },
      { type: "text", text: "SYS_CONTEXT" },
      { type: "image", data: "Zm9v", mimeType: "image/png" },
    ],
  );

  assert.deepEqual(
    prependSystemContext(
      extractTrailingUserPrompt(
        asTranscript([{ role: "user", content: "/swarm implement feature X", timestamp: 1 }]),
      ),
      "HINDSIGHT_MEMORY",
    ),
    [
      { type: "text", text: "/swarm implement feature X" },
      { type: "text", text: "HINDSIGHT_MEMORY" },
    ],
  );

  const tightSlash = prependSystemContext(
    [{ type: "text", text: "/swarm go" }],
    `HEAD_${"x".repeat(200)}_TAIL`,
    48,
  );
  assert.equal(tightSlash.length, 2);
  assert.equal(tightSlash[0]?.type === "text" ? tightSlash[0].text : "", "/swarm go");
  const totalBytes = tightSlash.reduce(
    (sum, b) => sum + (b.type === "text" ? Buffer.byteLength(b.text, "utf8") : 0),
    0,
  );
  assert.ok(totalBytes <= 48);
  assert.match(tightSlash[1]?.type === "text" ? tightSlash[1].text : "", /_TAIL$/);

  const hugeCmd = prependSystemContext(
    [{ type: "text", text: `/plan ${"你".repeat(40)}` }],
    "SYS",
    40,
  );
  assert.equal(hugeCmd.length, 1);
  const hugeCmdText = hugeCmd[0]?.type === "text" ? hugeCmd[0].text : "";
  assert.ok(Buffer.byteLength(hugeCmdText, "utf8") <= 40);
  assert.match(hugeCmdText, /^\/plan /);

  const seededSlash = buildSeededSessionPrompt(
    asTranscript([
      { role: "user", content: "earlier question", timestamp: 1 },
      assistantMsg([{ type: "text", text: "earlier reply" }], "stop", 2),
      { role: "user", content: "/plan next phase", timestamp: 3 },
    ]),
  );
  assert.equal(seededSlash.length, 2);
  assert.equal(seededSlash[0]?.type === "text" ? seededSlash[0].text : "", "/plan next phase");
  const ctxText = seededSlash[1]?.type === "text" ? seededSlash[1].text : "";
  assert.match(ctxText, /<conversation_history>/);
  assert.match(ctxText, /earlier reply/);

  assert.deepEqual(
    prependSystemContext(
      extractTrailingUserPrompt(
        asTranscript([{ role: "user", content: "normal question", timestamp: 1 }]),
      ),
      "SYS_PREFIX",
    ),
    [{ type: "text", text: "SYS_PREFIX\n\nnormal question" }],
  );
});

test("buildSeededSessionPrompt omits errored assistant messages even when they contain text blocks", () => {
  const seeded = buildSeededSessionPrompt(
    asTranscript([
      { role: "user", content: "first question", timestamp: 1 },
      assistantMsg([{ type: "text", text: "valid earlier answer" }], "stop", 2),
      assistantMsg(
        [{ type: "text", text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n" }],
        "error",
        3,
        { errorMessage: "NOT_FOUND (code 404): Requested entity was not found." },
      ),
      { role: "user", content: "continue", timestamp: 4 },
    ]),
  );

  assert.equal(seeded.length, 1);
  const text = seeded[0]?.type === "text" ? seeded[0].text : "";
  assert.match(text, /valid earlier answer/);
  assert.match(text, /continue$/);
  assert.equal(text.includes("NOT_FOUND"), false);
  assert.equal(text.includes("Requested entity was not found"), false);
});

test("resolveForkableParentAgyConversation resolves per-turn lastMessageId forks and rejects missing or mismatched markers", async () => {
  const parentState = agyConvData(2, {
    sessionId: "pi-parent",
    conversationId: "agy-parent-1",
    lastMessageId: "step-4",
  });
  const cleanBranch = [
    { type: "message", id: "u1", parentId: null, message: { role: "user" } },
    { type: "message", id: "a1", parentId: "u1", message: { role: "assistant" } },
    agyCustomEntry("m1", "a1", parentState),
    { type: "label", id: "lbl1", parentId: "m1" },
    { type: "usage", id: "u-usage", parentId: "lbl1" },
  ];

  assert.deepEqual(
    await resolveForkableParentAgyConversation({
      sessionId: "pi-child",
      cwd: "/work",
      branchEntries: cleanBranch,
    }),
    { conversationId: "agy-parent-1", turns: 2, messageId: "step-4" },
  );

  assert.equal(
    await resolveForkableParentAgyConversation({
      sessionId: "pi-child",
      cwd: "/work",
      branchEntries: [
        agyCustomEntry(
          "m-no-msg",
          "a1",
          agyConvData(2, { sessionId: "pi-parent", conversationId: "agy-parent-1" }),
        ),
      ],
    }),
    undefined,
  );
  assert.equal(
    await resolveForkableParentAgyConversation({
      sessionId: "pi-child",
      cwd: "/work",
      branchEntries: [...cleanBranch, { type: "message", id: "u2", message: { role: "user" } }],
    }),
    undefined,
  );
  assert.equal(
    await resolveForkableParentAgyConversation({
      sessionId: "pi-parent",
      cwd: "/work",
      branchEntries: cleanBranch,
    }),
    undefined,
  );
  assert.equal(
    await resolveForkableParentAgyConversation({
      sessionId: "pi-child",
      cwd: "/other",
      branchEntries: cleanBranch,
    }),
    undefined,
  );
  assert.equal(
    await resolveForkableParentAgyConversation({
      sessionId: "pi-child",
      cwd: "/work",
      branchEntries: [agyCustomEntry("m0", undefined, { ...parentState, turns: 0 })],
    }),
    undefined,
  );

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-fork-state-"));
  try {
    const parentFile = path.join(tmpDir, "parent.jsonl");
    const header = { type: "session", version: 3, id: "pi-parent", cwd: "/work" };
    fs.writeFileSync(parentFile, [header, ...cleanBranch].map((e) => JSON.stringify(e)).join("\n"));

    const assistantLeafBranch = cleanBranch.slice(0, 2);
    assert.deepEqual(
      await resolveForkableParentAgyConversation({
        sessionId: "pi-child",
        cwd: "/work",
        branchEntries: assistantLeafBranch,
        previousSessionFile: parentFile,
      }),
      { conversationId: "agy-parent-1", turns: 2, messageId: "step-4" },
    );

    assert.equal(
      await resolveForkableParentAgyConversation({
        sessionId: "pi-child",
        cwd: "/work",
        branchEntries: [
          ...assistantLeafBranch,
          agyCustomEntry("r1", "a1", {
            version: 1,
            kind: "reset",
            sessionId: "pi-parent",
            cwd: "/work",
          }),
        ],
        previousSessionFile: parentFile,
      }),
      undefined,
    );
    assert.equal(
      await resolveForkableParentAgyConversation({
        sessionId: "pi-child",
        cwd: "/work",
        branchEntries: [
          ...assistantLeafBranch,
          agyCustomEntry(
            "m-legacy",
            "a1",
            agyConvData(2, { sessionId: "pi-parent", conversationId: "agy-parent-1" }),
          ),
        ],
        previousSessionFile: parentFile,
      }),
      undefined,
    );

    const mismatchedHeaderFile = path.join(tmpDir, "mismatched-parent.jsonl");
    fs.writeFileSync(
      mismatchedHeaderFile,
      [{ type: "session", version: 3, id: "other-parent", cwd: "/work" }, ...cleanBranch]
        .map((e) => JSON.stringify(e))
        .join("\n"),
    );
    assert.equal(
      await resolveForkableParentAgyConversation({
        sessionId: "pi-child",
        cwd: "/work",
        branchEntries: assistantLeafBranch,
        previousSessionFile: mismatchedHeaderFile,
      }),
      undefined,
    );

    const noMsgIdParentFile = path.join(tmpDir, "no-msgid-parent.jsonl");
    fs.writeFileSync(
      noMsgIdParentFile,
      [
        header,
        ...assistantLeafBranch,
        agyCustomEntry(
          "m1",
          "a1",
          agyConvData(2, { sessionId: "pi-parent", conversationId: "agy-parent-1" }),
        ),
      ]
        .map((e) => JSON.stringify(e))
        .join("\n"),
    );
    assert.equal(
      await resolveForkableParentAgyConversation({
        sessionId: "pi-child",
        cwd: "/work",
        branchEntries: assistantLeafBranch,
        previousSessionFile: noMsgIdParentFile,
      }),
      undefined,
    );

    const corruptFile = path.join(tmpDir, "corrupt.jsonl");
    fs.writeFileSync(corruptFile, "{bad json\n");
    for (const file of [corruptFile, path.join(tmpDir, "missing.jsonl")]) {
      assert.equal(
        await resolveForkableParentAgyConversation({
          sessionId: "pi-child",
          cwd: "/work",
          branchEntries: assistantLeafBranch,
          previousSessionFile: file,
        }),
        undefined,
      );
    }

    const ac = new AbortController();
    ac.abort();
    assert.equal(
      await resolveForkableParentAgyConversation({
        sessionId: "pi-child",
        cwd: "/work",
        branchEntries: cleanBranch,
        previousSessionFile: parentFile,
        signal: ac.signal,
      }),
      undefined,
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("prependSystemContext, buildSeededSessionPrompt, and buildToolMediaContinuationPrompt preserve audio and resource blocks", () => {
  const audioBlock = { type: "audio" as const, data: "AAAA", mimeType: "audio/mpeg" };
  const pdfResourceBlock = {
    type: "resource" as const,
    resource: { uri: "file:///tmp/spec.pdf", mimeType: "application/pdf", blob: "JVBERi0=" },
  };
  const videoResourceBlock = {
    type: "resource" as const,
    resource: { uri: "file:///tmp/demo.mp4", mimeType: "video/mp4", blob: "AAAA" },
  };
  const imageBlock = { type: "image" as const, data: "PNGDATA", mimeType: "image/png" };

  assert.deepEqual(
    prependSystemContext(
      [{ type: "text", text: "inspect attachments" }, audioBlock, pdfResourceBlock],
      "Custom system rule.",
    ),
    [
      { type: "text", text: "Custom system rule.\n\ninspect attachments" },
      audioBlock,
      pdfResourceBlock,
    ],
  );

  const seeded = buildSeededSessionPrompt(
    asTranscript([
      { role: "user", content: "earlier question", timestamp: 1 },
      assistantMsg([{ type: "text", text: "earlier answer" }], "stop", 2),
      { role: "user", content: "current question", timestamp: 3 },
    ]),
    {
      trailingPrompt: [
        { type: "text", text: "review audio and pdf" },
        imageBlock,
        audioBlock,
        pdfResourceBlock,
        videoResourceBlock,
      ],
    },
  );
  assert.equal(seeded[0]?.type, "text");
  if (seeded[0]?.type === "text") {
    assert.match(seeded[0].text, /earlier answer/);
    assert.match(seeded[0].text, /review audio and pdf/);
  }
  assert.deepEqual(seeded.slice(1), [imageBlock, audioBlock, pdfResourceBlock, videoResourceBlock]);

  const continuation = buildToolMediaContinuationPrompt(
    [
      {
        callId: "c1",
        name: "read",
        label: "/tmp/chart.png",
        media: [
          {
            block: { type: "image", data: "CHART", mimeType: "image/png" },
            mimeType: "image/png",
            byteLength: 3,
            kind: "image",
          },
        ],
      },
    ],
    [{ type: "text", text: "also check these" }, audioBlock, pdfResourceBlock],
  );
  assert.equal(continuation[0]?.type, "text");
  assert.deepEqual(continuation.slice(1), [
    { type: "image", data: "CHART", mimeType: "image/png" },
    audioBlock,
    pdfResourceBlock,
  ]);
});

test("extractSystemPromptAppend and extractTrailingSystemPromptUpdate handle Pi 1.9.0 codemode/mcp_servers sections cleanly", () => {
  const turn1 = asTranscript([
    {
      role: "system",
      content: "",
      sections: {
        preamble:
          "You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.",
        codemode: "<codemode>\nAvailable tools\n</codemode>",
        mcp_servers: "<mcp_servers>\n- docs\n</mcp_servers>",
        hindsight: "Recall active.",
      },
      timestamp: 1,
    },
    { role: "user", content: "hello", timestamp: 2 },
  ]);

  assert.equal(
    extractSystemPromptAppend(turn1, { omitPiToolSections: false }),
    "<codemode>\nAvailable tools\n</codemode>\n\n<mcp_servers>\n- docs\n</mcp_servers>\n\nRecall active.",
  );
  assert.equal(extractSystemPromptAppend(turn1, { omitPiToolSections: true }), "Recall active.");
  assert.equal(extractTrailingSystemPromptUpdate(turn1), undefined);

  const a1 = assistantMsg([{ type: "text", text: "hi" }], "stop", 3);
  const nextUser = { role: "user" as const, content: "next", timestamp: 5 };

  assert.equal(
    extractTrailingSystemPromptUpdate(asTranscript([...turn1, a1, nextUser])),
    undefined,
  );
  assert.equal(
    extractTrailingSystemPromptUpdate(
      asTranscript([
        ...turn1,
        a1,
        {
          role: "system",
          content: "",
          sections: { tools: "<tools>updated</tools>" },
          toolsAdded: [{ name: "foo", description: "foo", parameters: {} }],
          timestamp: 4,
        },
        nextUser,
      ]),
    ),
    undefined,
  );

  const turn2CodemodeUpdate = asTranscript([
    ...turn1,
    a1,
    {
      role: "system",
      content: "",
      sections: {
        mcp_servers: null,
        rules: "<rules>Prefer the new docs tool.</rules>",
        codemode: "<codemode>\nUpdated namespaces: docs\n</codemode>",
      },
      timestamp: 4,
    },
    { role: "user", content: "use docs", timestamp: 5 },
  ]);
  const piModeUpdate = extractTrailingSystemPromptUpdate(turn2CodemodeUpdate, {
    omitPiToolSections: false,
  });
  assert.ok(piModeUpdate);
  assert.match(piModeUpdate, /Removed system prompt section "mcp_servers"\./);
  assert.match(piModeUpdate, /Updated system prompt section "codemode":/);
  assert.match(piModeUpdate, /Updated namespaces: docs/);
  assert.match(piModeUpdate, /Prefer the new docs tool/);
  assert.equal(
    extractTrailingSystemPromptUpdate(turn2CodemodeUpdate, { omitPiToolSections: true }),
    undefined,
  );

  assert.equal(
    extractTrailingSystemPromptUpdate(
      asTranscript([
        ...turn1,
        a1,
        {
          role: "system",
          content: "",
          sections: {
            model:
              "<model>\nYou are powered by the model Claude Opus 5.5 (id: claude-opus-5-5, provider: antigravity).\n</model>",
          },
          timestamp: 4,
        },
        nextUser,
      ]),
    ),
    undefined,
  );

  const turn2ModelAndCodemode = asTranscript([
    ...turn1,
    a1,
    {
      role: "system",
      content: "",
      sections: {
        model:
          "<model>\nYou are powered by the model Claude Opus 5.5 (id: claude-opus-5-5, provider: antigravity).\n</model>",
        codemode: "<codemode>\nUpdated namespaces: docs\n</codemode>",
      },
      timestamp: 4,
    },
    nextUser,
  ]);
  const mixedUpdate = extractTrailingSystemPromptUpdate(turn2ModelAndCodemode, {
    omitPiToolSections: false,
  });
  assert.ok(mixedUpdate);
  assert.equal(mixedUpdate.includes("powered by the model"), false);
  assert.match(mixedUpdate, /Updated system prompt section "codemode":/);
  assert.equal(
    extractTrailingSystemPromptUpdate(turn2ModelAndCodemode, { omitPiToolSections: true }),
    undefined,
  );
});

test("sanitizeSurrogates strips lone UTF-16 surrogates across truncation and prompts while keeping valid emoji", () => {
  const high = "\uD83D";
  const low = "\uDE00";
  const emoji = "😀";
  assert.equal(sanitizeSurrogates(`ok ${emoji} ${high} mid ${low} end`), `ok ${emoji}  mid  end`);
  const longLog = `HEAD${"x".repeat(995)}${emoji}${"y".repeat(5000)}END`;
  const [seed] = buildSeededSessionPrompt(
    asTranscript([
      toolResMsg("c1", "bash", longLog),
      { role: "user", content: "live", timestamp: 3 },
    ]),
    { maxBytes: 3000 },
  );
  assert.ok(seed?.type === "text");
  assert.match(seed.text, /HEAD.*\n\.\.\.\[truncated\]\n.*END\n<\/conversation_history>\n\nlive$/);
  assert.doesNotMatch(seed.text, /\p{Surrogate}/u);

  assert.deepEqual(
    extractTrailingUserPrompt(
      asTranscript([{ role: "user", content: `hi ${emoji}${high} there`, timestamp: 1 }]),
      { allowImages: false },
    ),
    [{ type: "text", text: `hi ${emoji} there` }],
  );

  const seeded = buildSeededSessionPrompt(
    asTranscript([
      { role: "user", content: `prior ${low}`, timestamp: 1 },
      assistantMsg([{ type: "text", text: `ans ${high}` }], "stop", 2),
      { role: "user", content: `/plan ${emoji}${high}`, timestamp: 3 },
    ]),
  );
  assert.equal(seeded[0]?.type, "text");
  if (seeded[0]?.type === "text") assert.equal(seeded[0].text, `/plan ${emoji}`);
  assert.equal(seeded[1]?.type, "text");
  if (seeded[1]?.type === "text") {
    assert.equal(seeded[1].text.includes(high), false);
    assert.equal(seeded[1].text.includes(low), false);
  }
});

test("per-turn lastMessageId enables /fork and /tree rewind resolution and rejects markers without lastMessageId", async () => {
  assert.deepEqual(
    parseAgyStateEntry(agyConvData(1, { lastMessageId: "step-2" })),
    agyConvData(1, { lastMessageId: "step-2" }),
  );

  const parsedBadMsgId = parseAgyStateEntry(agyConvData(1, { lastMessageId: "" }));
  assert.equal(parsedBadMsgId?.kind, "conversation");
  if (parsedBadMsgId?.kind === "conversation") {
    assert.equal(parsedBadMsgId.lastMessageId, undefined);
  }

  const u1 = { type: "message", id: "u1", parentId: null, message: { role: "user" } };
  const a1 = { type: "message", id: "a1", parentId: "u1", message: { role: "assistant" } };
  const st1 = agyCustomEntry("st1", "a1", agyConvData(1, { lastMessageId: "step-2" }));
  const u2 = { type: "message", id: "u2", parentId: "st1", message: { role: "user" } };
  const a2 = { type: "message", id: "a2", parentId: "u2", message: { role: "assistant" } };
  const st2 = agyCustomEntry("st2", "a2", agyConvData(2, { lastMessageId: "step-5" }));
  const allEntries = [u1, a1, st1, u2, a2, st2];

  const u2Alt = { type: "message", id: "u2-alt", parentId: "st1", message: { role: "user" } };
  assert.deepEqual(resolveAgyBranchState("pi-1", "/work", [u1, a1, st1, u2Alt], allEntries), {
    status: "fork",
    source: { conversationId: "agy-1", turns: 1, messageId: "step-2" },
  });

  const u2FromAssistant = {
    type: "message",
    id: "u2-from-a1",
    parentId: "a1",
    message: { role: "user" },
  };
  assert.deepEqual(resolveAgyBranchState("pi-1", "/work", [u1, a1, u2FromAssistant], allEntries), {
    status: "fork",
    source: { conversationId: "agy-1", turns: 1, messageId: "step-2" },
  });

  assert.deepEqual(
    resolveAgyBranchState("pi-1", "/work", [u1, a1, u2FromAssistant], [u1, a1, st1]),
    { status: "active", state: st1.data as never },
  );

  const a1Tool = { type: "message", id: "a1-tool", parentId: "u1", message: { role: "assistant" } };
  const tr1 = { type: "message", id: "tr1", parentId: "a1-tool", message: { role: "toolResult" } };
  const a1Final = {
    type: "message",
    id: "a1-final",
    parentId: "tr1",
    message: { role: "assistant" },
  };
  assert.equal(
    resolveAgyBranchState(
      "pi-1",
      "/work",
      [u1, a1Tool, u2Alt],
      [u1, a1Tool, tr1, a1Final, { ...st1, parentId: "a1-final" }],
    ).status,
    "invalidated",
  );

  assert.equal(
    resolveAgyBranchState(
      "pi-1",
      "/work",
      [u1, a1, { type: "branch_summary", id: "bs1", parentId: "a1" }, u2Alt],
      allEntries,
    ).status,
    "invalidated",
  );

  const reset0 = agyCustomEntry("r0", null, {
    version: 1,
    kind: "reset",
    sessionId: "pi-1",
    cwd: "/work",
  });
  const u1AfterReset = { ...u1, parentId: "r0" };
  const liveAssistant = {
    type: "message",
    id: "a2-live",
    parentId: "u2-from-a1",
    message: { role: "assistant" },
  };
  const liveToolResult = {
    type: "message",
    id: "tr2-live",
    parentId: "a2-live",
    message: { role: "toolResult" },
  };
  assert.equal(
    resolveInTurnBranchState(
      "pi-1",
      "/work",
      [reset0, u1AfterReset, a1, u2FromAssistant, liveAssistant, liveToolResult],
      [reset0, u1AfterReset, a1, st1, u2, a2, st2],
      "agy-forked-2",
    ),
    "ok",
  );
  assert.equal(
    resolveInTurnBranchState(
      "pi-1",
      "/work",
      [reset0, u1AfterReset, a1, u2FromAssistant, liveAssistant, liveToolResult],
      [reset0, u1AfterReset, a1, st1, u2, a2, st2],
      "agy-1",
    ),
    "invalidated",
  );

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-per-turn-fork-"));
  try {
    const parentFile = path.join(tmpDir, "parent.jsonl");
    const header = { type: "session", version: 3, id: "pi-1", cwd: "/work" };
    fs.writeFileSync(parentFile, [header, ...allEntries].map((e) => JSON.stringify(e)).join("\n"));

    assert.deepEqual(
      await resolveForkableParentAgyConversation({
        sessionId: "pi-child-fork",
        cwd: "/work",
        branchEntries: [u1, a1, st1],
        previousSessionFile: parentFile,
      }),
      { conversationId: "agy-1", turns: 1, messageId: "step-2" },
    );

    assert.deepEqual(
      await resolveForkableParentAgyConversation({
        sessionId: "pi-child-clone-a1",
        cwd: "/work",
        branchEntries: [u1, a1],
        previousSessionFile: parentFile,
      }),
      { conversationId: "agy-1", turns: 1, messageId: "step-2" },
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("resolveAgyBranchState skips empty failed Antigravity assistant entries while invalidating non-empty or foreign ones", () => {
  const u1 = { type: "message", id: "u1", parentId: null, message: { role: "user" } };
  const a1 = {
    type: "message",
    id: "a1",
    parentId: "u1",
    message: {
      role: "assistant",
      provider: "antigravity",
      stopReason: "stop",
      content: [{ type: "text", text: "ok" }],
    },
  };
  const st1 = agyCustomEntry("st1", "a1", agyConvData(1, { lastMessageId: "step-2" }));
  const u2 = { type: "message", id: "u2", parentId: "st1", message: { role: "user" } };
  const emptyAbortedAgy = {
    type: "message",
    id: "a2-abort",
    parentId: "u2",
    message: { role: "assistant", provider: "antigravity", stopReason: "aborted", content: [] },
  };
  const emptyErrorAgy = {
    type: "message",
    id: "a2-err",
    parentId: "a2-abort",
    message: { role: "assistant", provider: "antigravity", stopReason: "error", content: [] },
  };
  const u3 = { type: "message", id: "u3", parentId: "a2-err", message: { role: "user" } };

  assert.deepEqual(
    resolveAgyBranchState("pi-1", "/work", [u1, a1, st1, u2, emptyAbortedAgy, emptyErrorAgy, u3]),
    { status: "active", state: st1.data as never },
  );

  const a2 = {
    type: "message",
    id: "a2",
    parentId: "u2",
    message: {
      role: "assistant",
      provider: "antigravity",
      stopReason: "stop",
      content: [{ type: "text", text: "later" }],
    },
  };
  const st2 = agyCustomEntry("st2", "a2", agyConvData(2, { lastMessageId: "step-4" }));
  const omit = { type: "context_edit", targetId: emptyErrorAgy.id, replacement: null };
  const retry = [u1, a1, st1, u2, emptyErrorAgy, st2, omit];
  assert.deepEqual(resolveAgyBranchState("pi-1", "/work", retry), {
    status: "active",
    state: st2.data,
  });
  assert.equal(resolveInTurnBranchState("pi-1", "/work", retry), "ok");
  for (const edit of [
    { ...omit, targetId: u2.id },
    { ...omit, replacement: { content: [] } },
  ]) {
    assert.equal(
      resolveAgyBranchState("pi-1", "/work", [...retry.slice(0, -1), edit]).status,
      "invalidated",
    );
  }
  assert.deepEqual(
    resolveAgyBranchState(
      "pi-1",
      "/work",
      [u1, a1, st1, u2, emptyAbortedAgy, u3],
      [u1, a1, st1, u2, a2, st2],
    ),
    { status: "fork", source: { conversationId: "agy-1", turns: 1, messageId: "step-2" } },
  );

  const invalidCases: Array<{ label: string; entry: SessionEntryLike }> = [
    {
      label: "foreign provider",
      entry: {
        type: "message",
        id: "bad-provider",
        parentId: "u2",
        message: { role: "assistant", provider: "anthropic", stopReason: "aborted", content: [] },
      },
    },
    {
      label: "missing provider",
      entry: {
        type: "message",
        id: "no-provider",
        parentId: "u2",
        message: { role: "assistant", stopReason: "aborted", content: [] },
      },
    },
    {
      label: "non-empty content",
      entry: {
        type: "message",
        id: "non-empty",
        parentId: "u2",
        message: {
          role: "assistant",
          provider: "antigravity",
          stopReason: "aborted",
          content: [{ type: "text", text: "partial" }],
        },
      },
    },
    {
      label: "stopReason stop",
      entry: {
        type: "message",
        id: "empty-stop",
        parentId: "u2",
        message: { role: "assistant", provider: "antigravity", stopReason: "stop", content: [] },
      },
    },
    {
      label: "stopReason toolUse",
      entry: {
        type: "message",
        id: "empty-tooluse",
        parentId: "u2",
        message: { role: "assistant", provider: "antigravity", stopReason: "toolUse", content: [] },
      },
    },
  ];

  for (const { label, entry } of invalidCases) {
    assert.deepEqual(
      resolveAgyBranchState("pi-1", "/work", [u1, a1, st1, u2, entry, u3]),
      { status: "invalidated" },
      `expected invalidated for ${label}`,
    );
  }
});

test("buildOrphanedToolContinuationPrompt formats results, preserves tail under byte cap, and appends media and trailing user prompt", () => {
  const results: OrphanedToolResult[] = [
    { callId: "call-1", name: "bash", isError: false, text: "line1\nline2" },
    {
      callId: "call-2",
      name: "read",
      label: "missing.txt",
      isError: true,
      text: "ENOENT: no such file",
    },
  ];

  const merged = buildOrphanedToolContinuationPrompt(
    results,
    [
      {
        callId: "call-img",
        name: "read",
        label: "docs/diagram.png",
        media: [
          {
            block: { type: "image", data: "YWJj", mimeType: "image/png" },
            mimeType: "image/png",
            byteLength: 3,
            kind: "image",
          },
        ],
      },
    ],
    [{ type: "text", text: "now summarize both" }],
  );
  assert.equal(merged[0]?.type, "text");
  if (merged[0]?.type === "text") {
    assert.match(merged[0].text, /disconnected or timed out/);
    assert.match(merged[0].text, /1\. bash \[completed\]:\nline1\nline2/);
    assert.match(merged[0].text, /2\. read \("missing\.txt"\) \[error\]:\nENOENT: no such file/);
    assert.match(merged[0].text, /1\. read \("docs\/diagram\.png"\) — image\/png/);
    assert.match(merged[0].text, /now summarize both$/);
  }
  assert.deepEqual(merged.slice(1), [{ type: "image", data: "YWJj", mimeType: "image/png" }]);

  const hugePrefix = "A".repeat(MAX_AGY_PROMPT_BYTES + 10_000);
  const tailMarker = "FINAL_EXIT_LINE_你好";
  const capped = buildOrphanedToolContinuationPrompt(
    [{ callId: "call-big", name: "bash", isError: false, text: `${hugePrefix}\n${tailMarker}` }],
    [],
    [{ type: "text", text: "user-follow-up" }],
  );
  const totalTextBytes = capped.reduce(
    (sum, block) => sum + (block.type === "text" ? Buffer.byteLength(block.text, "utf8") : 0),
    0,
  );
  assert.ok(totalTextBytes <= MAX_AGY_PROMPT_BYTES);
  const firstText = capped[0]?.type === "text" ? capped[0].text : "";
  assert.match(firstText, /\.\.\.\[truncated\]/);
  assert.ok(firstText.includes(tailMarker));
  assert.match(firstText, /user-follow-up$/);
});
