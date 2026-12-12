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
  truncateHeadChars,
} from "../src/provider/prompt.ts";
import {
  AGY_STATE_ENTRY_TYPE,
  parseAgyStateEntry,
  resolveAgyBranchState,
  resolveForkableParentAgyConversation,
  resolveInTurnBranchState,
  type SessionEntryLike,
} from "../src/provider/state.ts";

function asTranscript(messages: TranscriptContext["messages"]): TranscriptContext["messages"] {
  return messages;
}

test("extractSystemPromptAppend strips all built-in Pi sections while preserving custom extensions", () => {
  const messages = asTranscript([
    {
      role: "system",
      content: "Base custom note.",
      sections: {
        preamble: "You are a coding assistant running inside pi, a coding agent harness.",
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
    {
      role: "system",
      content: "",
      sections: {
        hindsight: "Recall enabled.",
      },
      timestamp: 2,
    },
  ]);

  const append = extractSystemPromptAppend(messages);
  assert.equal(
    append,
    "Base custom note.\n\n# Custom Rule\nFollow strict types.\n\nRecall enabled.",
  );
  assert.equal(append?.includes("running inside pi"), false);
  assert.equal(append?.includes("Available tools"), false);
  assert.equal(append?.includes("Pi documentation"), false);
  assert.equal(append?.includes("available_skills"), false);
  assert.equal(append?.includes("powered by the model"), false);
  assert.equal(append?.includes("/tmp/work"), false);
});

test("extractTrailingUserPrompt merges contiguous user turns, strips system messages, and caps UTF-8 bytes", () => {
  const messages = asTranscript([
    {
      role: "assistant",
      content: [],
      api: "a",
      provider: "antigravity",
      model: "m",
      usage: {} as never,
      stopReason: "stop",
      timestamp: 1,
    },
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

  const blocks = extractTrailingUserPrompt(messages, { allowImages: true });
  assert.deepEqual(blocks, [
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
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "c1", name: "read", arguments: {} }],
        api: "a",
        provider: "antigravity",
        model: "m",
        usage: {} as never,
        stopReason: "toolUse",
        timestamp: 1,
      },
      {
        role: "toolResult",
        toolCallId: "c1",
        toolName: "read",
        content: [{ type: "text", text: "ok" }],
        isError: false,
        timestamp: 2,
      },
      { role: "system", content: "ignored", timestamp: 3 },
    ]),
    new Set(["c1"]),
  );
  assert.equal(results.length, 1);
  assert.equal(results[0]?.callId, "c1");
});

test("isContinuationAfterToolUse distinguishes pure tool continuations from steered user turns", () => {
  const assistantTurn = {
    role: "assistant" as const,
    content: [
      { type: "toolCall" as const, id: "c1", name: "bash", arguments: {} },
      { type: "toolCall" as const, id: "c2", name: "edit", arguments: {} },
    ],
    api: "a",
    provider: "antigravity",
    model: "m",
    usage: {} as never,
    stopReason: "toolUse" as const,
    timestamp: 1,
  };
  const toolResult1 = {
    role: "toolResult" as const,
    toolCallId: "c1",
    toolName: "bash",
    content: [{ type: "text" as const, text: "ok1" }],
    isError: false,
    timestamp: 2,
  };
  const toolResult2 = {
    role: "toolResult" as const,
    toolCallId: "c2",
    toolName: "edit",
    content: [{ type: "text" as const, text: "ok2" }],
    isError: false,
    timestamp: 3,
  };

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
  const stagedPdf = splitToolResultMedia(
    {
      callId: "c-pdf",
      name: "read",
      content: [{ type: "text", text: "Read PDF file [application/pdf] (5 B)" }],
      isError: false,
    },
    {
      allowMedia: true,
      label: "/tmp/spec.pdf",
      stagedMedia: [{ block: pdfBlock, mimeType: "application/pdf", byteLength: 5, kind: "pdf" }],
    },
  );
  assert.match(
    stagedPdf.mcpContent[1]?.type === "text" ? stagedPdf.mcpContent[1].text : "",
    /1 media attachment\(s\) \(application\/pdf\) delivered inline/,
  );

  const omittedStaged = splitToolResultMedia(
    {
      callId: "c-pdf",
      name: "read",
      content: [{ type: "text", text: "Read PDF file [application/pdf] (5 B)" }],
      isError: false,
    },
    {
      allowMedia: false,
      stagedMedia: [{ block: pdfBlock, mimeType: "application/pdf", byteLength: 5, kind: "pdf" }],
    },
  );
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
  assert.match(
    continuation[0]?.type === "text" ? continuation[0].text : "",
    /1\. read \("s07\/ep001\/refs\/suanian_face2\.jpg"\) — image\/jpeg/,
  );
  assert.match(
    continuation[0]?.type === "text" ? continuation[0].text : "",
    /2\. read \("grid\.png"\) — image\/png/,
  );
  assert.match(continuation[0]?.type === "text" ? continuation[0].text : "", /also check lighting/);
  assert.deepEqual(continuation.slice(1), [
    { type: "image", data: "Zm9v", mimeType: "image/jpeg" },
    { type: "image", data: "YmFy", mimeType: "image/png" },
    { type: "image", data: "dXNlcg==", mimeType: "image/webp" },
  ]);

  // Mixed media + size-cap enforcement (trailing user media counts toward 30 MB budget).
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
  const markerT1 = {
    type: "custom",
    customType: AGY_STATE_ENTRY_TYPE,
    data: {
      version: 1,
      kind: "conversation",
      sessionId: "pi-1",
      conversationId: "acp-1",
      cwd: "/work",
      turns: 1,
    },
  };
  const markerT3 = {
    type: "custom",
    customType: AGY_STATE_ENTRY_TYPE,
    data: {
      version: 1,
      kind: "conversation",
      sessionId: "pi-1",
      conversationId: "acp-1",
      cwd: "/work",
      turns: 3,
    },
  };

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
    {
      status: "active",
      state: markerT1.data,
    },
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
      {
        type: "custom",
        customType: AGY_STATE_ENTRY_TYPE,
        data: { version: 1, kind: "reset", sessionId: "pi-1", cwd: "/work" },
      },
    ]).status,
    "reset",
  );
  for (const invalidType of ["compaction", "branch_summary", "context_edit"]) {
    assert.equal(
      resolveAgyBranchState("pi-1", "/work", [markerT1, { type: invalidType }]).status,
      "invalidated",
    );
  }
  // Tree rewind: branch ends at turns=1 while allEntries already advanced acp-1 to turns=3.
  assert.equal(
    resolveAgyBranchState("pi-1", "/work", [markerT1], [markerT1, markerT3]).status,
    "invalidated",
  );
});

test("resolveInTurnBranchState allows trailing live-turn messages while enforcing reset, compaction, ownership, and tree rewind", () => {
  const markerT4 = {
    type: "custom",
    customType: AGY_STATE_ENTRY_TYPE,
    data: {
      version: 1,
      kind: "conversation",
      sessionId: "pi-1",
      conversationId: "acp-1",
      cwd: "/work",
      turns: 4,
    },
  };
  const markerT5 = {
    type: "custom",
    customType: AGY_STATE_ENTRY_TYPE,
    data: {
      version: 1,
      kind: "conversation",
      sessionId: "pi-1",
      conversationId: "acp-1",
      cwd: "/work",
      turns: 5,
    },
  };

  // Turn 1 before antigravity-state is persisted at agent_end.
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

  // Turn N mid-turn steering / subagent-notify / usage entries after antigravity-state(turns=4).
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

  // Explicit reset marker.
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

  // Compaction / branch_summary / context_edit, wrong session/cwd, and /tree rewind still invalidate.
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

  // Seeded prompt keeps total bytes <= maxBytes and preserves </conversation_history> + live tail.
  const transcriptWithBigHistory = asTranscript([
    { role: "user", content: `OLD_TURN ${"H".repeat(2_000)}`, timestamp: 1 },
    {
      role: "assistant",
      content: [{ type: "text", text: "RECENT_ASSISTANT_CONTEXT" }],
      api: "a",
      provider: "antigravity",
      model: "m",
      usage: {} as never,
      stopReason: "stop",
      timestamp: 2,
    },
    { role: "user", content: "LIVE_STEERING_NOTICE_COMPLETE", timestamp: 3 },
  ]);
  const seededBudgeted = buildSeededSessionPrompt(transcriptWithBigHistory, {
    maxBytes: 750,
  });
  const seededBudgetedText = seededBudgeted[0]?.type === "text" ? seededBudgeted[0].text : "";
  assert.ok(Buffer.byteLength(seededBudgetedText, "utf8") <= 750);
  assert.match(seededBudgetedText, /<\/conversation_history>/);
  assert.match(seededBudgetedText, /RECENT_ASSISTANT_CONTEXT/);
  assert.match(seededBudgetedText, /LIVE_STEERING_NOTICE_COMPLETE$/);
  assert.equal(seededBudgetedText.includes("OLD_TURN"), false);

  // Pure image continuation (no trailing user message) with trailingPrompt.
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
    {
      role: "assistant",
      content: [{ type: "toolCall", id: "c1", name: "read", arguments: { path: "shot.png" } }],
      api: "a",
      provider: "antigravity",
      model: "m",
      usage: {} as never,
      stopReason: "toolUse",
      timestamp: 2,
    },
    {
      role: "toolResult",
      toolCallId: "c1",
      toolName: "read",
      content: [{ type: "text", text: "Read image file [image/png]" }],
      isError: false,
      timestamp: 3,
    },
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

  // Tight maxBytes fallback (historyBudget <= 64) still preserves trailingPrompt + image.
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
  // 1. Single-turn [system, user] matches extractTrailingUserPrompt identically (no wrapper).
  const singleTurn = asTranscript([
    { role: "system", content: "sys", timestamp: 0 },
    { role: "user", content: "Summarize this", timestamp: 1 },
  ]);
  assert.deepEqual(buildSeededSessionPrompt(singleTurn), extractTrailingUserPrompt(singleTurn));

  // 2. Post-compaction [system, compactionSummary, kept turns, new user with image].
  const postCompaction = asTranscript([
    { role: "system", content: "sys", timestamp: 0 },
    {
      role: "user",
      content:
        "The conversation history before this point was compacted into the following summary:\n\n<summary>\nGoal: fix auth\n</summary>",
      timestamp: 1,
    },
    { role: "user", content: "Check login.ts", timestamp: 2 },
    {
      role: "assistant",
      content: [
        { type: "thinking", thinking: "secret internal thought" },
        { type: "text", text: "Reading login.ts now." },
        { type: "toolCall", id: "c1", name: "read", arguments: { path: "login.ts" } },
      ],
      api: "antigravity-acp",
      provider: "antigravity",
      model: "m",
      usage: {} as never,
      stopReason: "toolUse",
      timestamp: 3,
    },
    {
      role: "toolResult",
      toolCallId: "c1",
      toolName: "read",
      content: [{ type: "text", text: "export const ok = true;" }],
      isError: false,
      timestamp: 4,
    },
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
  assert.match(seededText, /\[Tool result \(read\)\]:\nexport const ok = true;/);
  assert.equal(seededText.includes("secret internal thought"), false);
  assert.match(seededText, /Now inspect this screenshot$/);
  assert.deepEqual(seeded[1], { type: "image", data: "aW1n", mimeType: "image/png" });

  // 3. Byte-capped transcript preserves compaction <summary> and live prompt while dropping oldest middle turns.
  const huge = asTranscript([
    {
      role: "user",
      content:
        "The conversation history before this point was compacted into the following summary:\n\n<summary>\nCHECKPOINT_KEEP\n</summary>",
      timestamp: 1,
    },
    { role: "user", content: `OLD_TURN_DROP ${"x".repeat(400)}`, timestamp: 2 },
    { role: "user", content: "NEWEST_KEPT_TURN", timestamp: 3 },
    {
      role: "assistant",
      content: [{ type: "text", text: "LATEST_REPLY" }],
      api: "a",
      provider: "antigravity",
      model: "m",
      usage: {} as never,
      stopReason: "stop",
      timestamp: 4,
    },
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
  // 1. prependSystemContext keeps /plan and /swarm in block 0, puts customSys in block 1.
  const planBlocks = prependSystemContext(
    [
      { type: "text", text: "  /plan build auth" },
      { type: "image", data: "Zm9v", mimeType: "image/png" },
    ],
    "SYS_CONTEXT",
  );
  assert.deepEqual(planBlocks, [
    { type: "text", text: "  /plan build auth" },
    { type: "text", text: "SYS_CONTEXT" },
    { type: "image", data: "Zm9v", mimeType: "image/png" },
  ]);

  // 2. prependSystemContext handles trailing slash commands with two-block rule.
  const turn1Swarm = prependSystemContext(
    extractTrailingUserPrompt(
      asTranscript([{ role: "user", content: "/swarm implement feature X", timestamp: 1 }]),
    ),
    "HINDSIGHT_MEMORY",
  );
  assert.deepEqual(turn1Swarm, [
    { type: "text", text: "/swarm implement feature X" },
    { type: "text", text: "HINDSIGHT_MEMORY" },
  ]);

  // 3. Tight maxBytes keeps total UTF-8 bytes <= maxBytes when splitting slash + customSys.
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

  // Oversized command text exceeding maxBytes head-truncates cleanly and omits customSys.
  const hugeCmd = prependSystemContext(
    [{ type: "text", text: `/plan ${"你".repeat(40)}` }],
    "SYS",
    40,
  );
  assert.equal(hugeCmd.length, 1);
  const hugeCmdText = hugeCmd[0]?.type === "text" ? hugeCmd[0].text : "";
  assert.ok(Buffer.byteLength(hugeCmdText, "utf8") <= 40);
  assert.match(hugeCmdText, /^\/plan /);

  // 4. buildSeededSessionPrompt with prior history emits [command, history] for slash prompts.
  const seededSlash = buildSeededSessionPrompt(
    asTranscript([
      { role: "user", content: "earlier question", timestamp: 1 },
      {
        role: "assistant",
        content: [{ type: "text", text: "earlier reply" }],
        api: "a",
        provider: "antigravity",
        model: "m",
        usage: {} as never,
        stopReason: "stop",
        timestamp: 2,
      },
      { role: "user", content: "/plan next phase", timestamp: 3 },
    ]),
  );
  assert.equal(seededSlash.length, 2);
  assert.equal(seededSlash[0]?.type === "text" ? seededSlash[0].text : "", "/plan next phase");
  const ctxText = seededSlash[1]?.type === "text" ? seededSlash[1].text : "";
  assert.match(ctxText, /<conversation_history>/);
  assert.match(ctxText, /earlier reply/);

  // 5. Non-slash prompts remain single-block with prepended customSys.
  const normal = prependSystemContext(
    extractTrailingUserPrompt(
      asTranscript([{ role: "user", content: "normal question", timestamp: 1 }]),
    ),
    "SYS_PREFIX",
  );
  assert.deepEqual(normal, [{ type: "text", text: "SYS_PREFIX\n\nnormal question" }]);
});

test("buildSeededSessionPrompt omits errored assistant messages even when they contain text blocks", () => {
  const seeded = buildSeededSessionPrompt(
    asTranscript([
      { role: "user", content: "first question", timestamp: 1 },
      {
        role: "assistant",
        content: [{ type: "text", text: "valid earlier answer" }],
        api: "a",
        provider: "antigravity",
        model: "m",
        usage: {} as never,
        stopReason: "stop",
        timestamp: 2,
      },
      {
        role: "assistant",
        content: [
          { type: "text", text: "\n⚠ NOT_FOUND (code 404): Requested entity was not found.\n" },
        ],
        api: "a",
        provider: "antigravity",
        model: "m",
        usage: {} as never,
        stopReason: "error",
        errorMessage: "NOT_FOUND (code 404): Requested entity was not found.",
        timestamp: 3,
      },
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
  const parentState = {
    version: 1,
    kind: "conversation",
    sessionId: "pi-parent",
    conversationId: "agy-parent-1",
    cwd: "/work",
    turns: 2,
    lastMessageId: "step-4",
  };
  const cleanBranch = [
    { type: "message", id: "u1", parentId: null, message: { role: "user" } },
    { type: "message", id: "a1", parentId: "u1", message: { role: "assistant" } },
    {
      type: "custom",
      id: "m1",
      parentId: "a1",
      customType: AGY_STATE_ENTRY_TYPE,
      data: parentState,
    },
    { type: "label", id: "lbl1", parentId: "m1" },
    { type: "usage", id: "u-usage", parentId: "lbl1" },
  ];

  // 1. Direct marker with lastMessageId resolves immediately even without previousSessionFile.
  assert.deepEqual(
    await resolveForkableParentAgyConversation({
      sessionId: "pi-child",
      cwd: "/work",
      branchEntries: cleanBranch,
    }),
    {
      conversationId: "agy-parent-1",
      turns: 2,
      messageId: "step-4",
    },
  );

  // 2. Markers lacking lastMessageId, with turns === 0, same sessionId, wrong cwd, or trailing context entry return undefined.
  assert.equal(
    await resolveForkableParentAgyConversation({
      sessionId: "pi-child",
      cwd: "/work",
      branchEntries: [
        {
          type: "custom",
          id: "m-no-msg",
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
      branchEntries: [
        {
          type: "custom",
          id: "m0",
          customType: AGY_STATE_ENTRY_TYPE,
          data: { ...parentState, turns: 0 },
        },
      ],
    }),
    undefined,
  );

  // 3. Assistant-leaf lookup via previousSessionFile (e.g. /tree + /clone) resolves trailing marker with lastMessageId.
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-fork-state-"));
  try {
    const parentFile = path.join(tmpDir, "parent.jsonl");
    const header = { type: "session", version: 3, id: "pi-parent", cwd: "/work" };
    fs.writeFileSync(
      parentFile,
      [header, ...cleanBranch].map((entry) => JSON.stringify(entry)).join("\n"),
    );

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

    // A branch ending on a reset or lastMessageId-less marker must NOT bypass it to fork an earlier assistant leaf.
    assert.equal(
      await resolveForkableParentAgyConversation({
        sessionId: "pi-child",
        cwd: "/work",
        branchEntries: [
          ...assistantLeafBranch,
          {
            type: "custom",
            id: "r1",
            parentId: "a1",
            customType: AGY_STATE_ENTRY_TYPE,
            data: { version: 1, kind: "reset", sessionId: "pi-parent", cwd: "/work" },
          },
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
          {
            type: "custom",
            id: "m-legacy",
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
        ],
        previousSessionFile: parentFile,
      }),
      undefined,
    );

    // Mismatched parent session header returns undefined.
    const mismatchedHeaderFile = path.join(tmpDir, "mismatched-parent.jsonl");
    fs.writeFileSync(
      mismatchedHeaderFile,
      [{ type: "session", version: 3, id: "other-parent", cwd: "/work" }, ...cleanBranch]
        .map((entry) => JSON.stringify(entry))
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

    // Parent marker without lastMessageId returns undefined.
    const noMsgIdParentFile = path.join(tmpDir, "no-msgid-parent.jsonl");
    fs.writeFileSync(
      noMsgIdParentFile,
      [
        header,
        ...assistantLeafBranch,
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
      ]
        .map((entry) => JSON.stringify(entry))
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

    // Corrupt JSONL or missing file returns undefined cleanly.
    const corruptFile = path.join(tmpDir, "corrupt.jsonl");
    fs.writeFileSync(corruptFile, "{bad json\n");
    assert.equal(
      await resolveForkableParentAgyConversation({
        sessionId: "pi-child",
        cwd: "/work",
        branchEntries: assistantLeafBranch,
        previousSessionFile: corruptFile,
      }),
      undefined,
    );
    assert.equal(
      await resolveForkableParentAgyConversation({
        sessionId: "pi-child",
        cwd: "/work",
        branchEntries: assistantLeafBranch,
        previousSessionFile: path.join(tmpDir, "missing.jsonl"),
      }),
      undefined,
    );

    // Aborted signal returns undefined cleanly.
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
    resource: {
      uri: "file:///tmp/spec.pdf",
      mimeType: "application/pdf",
      blob: "JVBERi0=",
    },
  };
  const videoResourceBlock = {
    type: "resource" as const,
    resource: {
      uri: "file:///tmp/demo.mp4",
      mimeType: "video/mp4",
      blob: "AAAA",
    },
  };
  const imageBlock = { type: "image" as const, data: "PNGDATA", mimeType: "image/png" };

  const prefixed = prependSystemContext(
    [{ type: "text", text: "inspect attachments" }, audioBlock, pdfResourceBlock],
    "Custom system rule.",
  );
  assert.deepEqual(prefixed, [
    { type: "text", text: "Custom system rule.\n\ninspect attachments" },
    audioBlock,
    pdfResourceBlock,
  ]);

  const seeded = buildSeededSessionPrompt(
    asTranscript([
      { role: "user", content: "earlier question", timestamp: 1 },
      {
        role: "assistant",
        content: [{ type: "text", text: "earlier answer" }],
        api: "antigravity-acp",
        provider: "antigravity",
        model: "gemini-4-neon",
        usage: {
          input: 0,
          output: 0,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 0,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        stopReason: "stop",
        timestamp: 2,
      },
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
        preamble: "Pi preamble",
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
  // Turn 1 has no prior assistant/toolResult message, so trailing update must stay undefined.
  assert.equal(extractTrailingSystemPromptUpdate(turn1), undefined);

  const turn2NoUpdate = asTranscript([
    ...turn1,
    {
      role: "assistant",
      content: [{ type: "text", text: "hi" }],
      api: "antigravity-acp",
      provider: "antigravity",
      model: "gemini-4-neon",
      usage: {} as never,
      stopReason: "stop",
      timestamp: 3,
    },
    { role: "user", content: "next", timestamp: 4 },
  ]);
  assert.equal(extractTrailingSystemPromptUpdate(turn2NoUpdate), undefined);

  const turn2ToolDeltaOnly = asTranscript([
    ...turn1,
    {
      role: "assistant",
      content: [{ type: "text", text: "hi" }],
      api: "antigravity-acp",
      provider: "antigravity",
      model: "gemini-4-neon",
      usage: {} as never,
      stopReason: "stop",
      timestamp: 3,
    },
    {
      role: "system",
      content: "",
      sections: { tools: "<tools>updated</tools>" },
      toolsAdded: [{ name: "foo", description: "foo", parameters: {} }],
      timestamp: 4,
    },
    { role: "user", content: "next", timestamp: 5 },
  ]);
  assert.equal(extractTrailingSystemPromptUpdate(turn2ToolDeltaOnly), undefined);

  const turn2CodemodeUpdate = asTranscript([
    ...turn1,
    {
      role: "assistant",
      content: [{ type: "text", text: "hi" }],
      api: "antigravity-acp",
      provider: "antigravity",
      model: "gemini-4-neon",
      usage: {} as never,
      stopReason: "stop",
      timestamp: 3,
    },
    {
      role: "system",
      content: "",
      sections: {
        mcp_servers: null,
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
  assert.equal(
    extractTrailingSystemPromptUpdate(turn2CodemodeUpdate, { omitPiToolSections: true }),
    undefined,
  );

  // Pi 1.9.1 emits a built-in `model` section delta on /model switches; never forward it to agy.
  const turn2ModelSwitchOnly = asTranscript([
    ...turn1,
    {
      role: "assistant",
      content: [{ type: "text", text: "hi" }],
      api: "antigravity-acp",
      provider: "antigravity",
      model: "gemini-4-neon",
      usage: {} as never,
      stopReason: "stop",
      timestamp: 3,
    },
    {
      role: "system",
      content: "",
      sections: {
        model:
          "<model>\nYou are powered by the model Claude Opus 5.5 (id: claude-opus-5-5, provider: antigravity).\n</model>",
      },
      timestamp: 4,
    },
    { role: "user", content: "next", timestamp: 5 },
  ]);
  assert.equal(extractTrailingSystemPromptUpdate(turn2ModelSwitchOnly), undefined);

  const turn2ModelAndCodemode = asTranscript([
    ...turn1,
    {
      role: "assistant",
      content: [{ type: "text", text: "hi" }],
      api: "antigravity-acp",
      provider: "antigravity",
      model: "gemini-4-neon",
      usage: {} as never,
      stopReason: "stop",
      timestamp: 3,
    },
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
    { role: "user", content: "next", timestamp: 5 },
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

  // Cutting in the middle of a surrogate pair must not emit an unpaired surrogate.
  const truncated = truncateHeadChars(`ab${emoji}cd`, 3);
  assert.equal(truncated, "ab\n...[truncated]");

  const prompt = extractTrailingUserPrompt(
    asTranscript([{ role: "user", content: `hi ${emoji}${high} there`, timestamp: 1 }]),
    { allowImages: false },
  );
  assert.deepEqual(prompt, [{ type: "text", text: `hi ${emoji} there` }]);

  const seeded = buildSeededSessionPrompt(
    asTranscript([
      { role: "user", content: `prior ${low}`, timestamp: 1 },
      {
        role: "assistant",
        content: [{ type: "text", text: `ans ${high}` }],
        api: "antigravity-acp",
        provider: "antigravity",
        model: "gemini-4-neon",
        usage: {} as never,
        stopReason: "stop",
        timestamp: 2,
      },
      { role: "user", content: `/plan ${emoji}${high}`, timestamp: 3 },
    ]),
  );
  assert.equal(seeded[0]?.type, "text");
  if (seeded[0]?.type === "text") {
    assert.equal(seeded[0].text, `/plan ${emoji}`);
  }
  assert.equal(seeded[1]?.type, "text");
  if (seeded[1]?.type === "text") {
    assert.equal(seeded[1].text.includes(high), false);
    assert.equal(seeded[1].text.includes(low), false);
  }
});

test("per-turn lastMessageId enables /fork and /tree rewind resolution and rejects markers without lastMessageId", async () => {
  const parsed = parseAgyStateEntry({
    version: 1,
    kind: "conversation",
    sessionId: "pi-1",
    conversationId: "agy-1",
    cwd: "/work",
    turns: 1,
    lastMessageId: "step-2",
  });
  assert.deepEqual(parsed, {
    version: 1,
    kind: "conversation",
    sessionId: "pi-1",
    conversationId: "agy-1",
    cwd: "/work",
    turns: 1,
    lastMessageId: "step-2",
  });

  // Invalid lastMessageId is safely ignored rather than poisoning the state entry.
  const parsedBadMsgId = parseAgyStateEntry({
    version: 1,
    kind: "conversation",
    sessionId: "pi-1",
    conversationId: "agy-1",
    cwd: "/work",
    turns: 1,
    lastMessageId: "",
  });
  assert.equal(parsedBadMsgId?.kind, "conversation");
  if (parsedBadMsgId?.kind === "conversation") {
    assert.equal(parsedBadMsgId.lastMessageId, undefined);
  }

  const u1 = { type: "message", id: "u1", parentId: null, message: { role: "user" } };
  const a1 = { type: "message", id: "a1", parentId: "u1", message: { role: "assistant" } };
  const st1 = {
    type: "custom",
    id: "st1",
    parentId: "a1",
    customType: AGY_STATE_ENTRY_TYPE,
    data: {
      version: 1,
      kind: "conversation",
      sessionId: "pi-1",
      conversationId: "agy-1",
      cwd: "/work",
      turns: 1,
      lastMessageId: "step-2",
    },
  };
  const u2 = { type: "message", id: "u2", parentId: "st1", message: { role: "user" } };
  const a2 = { type: "message", id: "a2", parentId: "u2", message: { role: "assistant" } };
  const st2 = {
    type: "custom",
    id: "st2",
    parentId: "a2",
    customType: AGY_STATE_ENTRY_TYPE,
    data: {
      version: 1,
      kind: "conversation",
      sessionId: "pi-1",
      conversationId: "agy-1",
      cwd: "/work",
      turns: 2,
      lastMessageId: "step-5",
    },
  };
  const allEntries = [u1, a1, st1, u2, a2, st2];

  // 1. /tree selecting user message u2 (newLeafId = u2.parentId = st1) + new user prompt u2'.
  const u2Alt = { type: "message", id: "u2-alt", parentId: "st1", message: { role: "user" } };
  assert.deepEqual(resolveAgyBranchState("pi-1", "/work", [u1, a1, st1, u2Alt], allEntries), {
    status: "fork",
    source: { conversationId: "agy-1", turns: 1, messageId: "step-2" },
  });

  // 2. /tree selecting assistant message a1 (st1 is a direct child in allEntries) + new user prompt.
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

  // 3. /tree selecting assistant message a1 when conversation never advanced beyond turn 1 -> active.
  assert.deepEqual(
    resolveAgyBranchState("pi-1", "/work", [u1, a1, u2FromAssistant], [u1, a1, st1]),
    {
      status: "active",
      state: {
        version: 1,
        kind: "conversation",
        sessionId: "pi-1",
        conversationId: "agy-1",
        cwd: "/work",
        turns: 1,
        lastMessageId: "step-2",
      },
    },
  );

  // 4. /tree selecting an intermediate toolCall assistant message (followed by toolResult, not st1) -> invalidated.
  const a1Tool = { type: "message", id: "a1-tool", parentId: "u1", message: { role: "assistant" } };
  const tr1 = { type: "message", id: "tr1", parentId: "a1-tool", message: { role: "toolResult" } };
  const a1Final = {
    type: "message",
    id: "a1-final",
    parentId: "tr1",
    message: { role: "assistant" },
  };
  const st1AfterTool = { ...st1, parentId: "a1-final" };
  assert.equal(
    resolveAgyBranchState(
      "pi-1",
      "/work",
      [u1, a1Tool, u2Alt],
      [u1, a1Tool, tr1, a1Final, st1AfterTool],
    ).status,
    "invalidated",
  );

  // 5. /tree with branch_summary between a1 and new user message -> invalidated (must seed summary).
  assert.equal(
    resolveAgyBranchState(
      "pi-1",
      "/work",
      [u1, a1, { type: "branch_summary", id: "bs1", parentId: "a1" }, u2Alt],
      allEntries,
    ).status,
    "invalidated",
  );

  // 6. Mid-turn continuation after a /tree fork keeps the newly forked conversation valid,
  // even if an earlier /agy-reset existed before a1 in the same session.
  const reset0 = {
    type: "custom",
    id: "r0",
    parentId: null,
    customType: AGY_STATE_ENTRY_TYPE,
    data: { version: 1, kind: "reset", sessionId: "pi-1", cwd: "/work" },
  };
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
  // Same branch with the stale parent conversationId is still invalidated.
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

  // 7. Cross-session /fork mid-conversation (parent advanced past st1) succeeds immediately with messageId.
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-per-turn-fork-"));
  try {
    const parentFile = path.join(tmpDir, "parent.jsonl");
    const header = { type: "session", version: 3, id: "pi-1", cwd: "/work" };
    fs.writeFileSync(
      parentFile,
      [header, ...allEntries].map((entry) => JSON.stringify(entry)).join("\n"),
    );

    const forkedAtMarker = await resolveForkableParentAgyConversation({
      sessionId: "pi-child-fork",
      cwd: "/work",
      branchEntries: [u1, a1, st1],
      previousSessionFile: parentFile,
    });
    assert.deepEqual(forkedAtMarker, {
      conversationId: "agy-1",
      turns: 1,
      messageId: "step-2",
    });

    // Cross-session /clone after /tree landing on assistant leaf a1 also resolves st1 from parentFile.
    const clonedAtAssistant = await resolveForkableParentAgyConversation({
      sessionId: "pi-child-clone-a1",
      cwd: "/work",
      branchEntries: [u1, a1],
      previousSessionFile: parentFile,
    });
    assert.deepEqual(clonedAtAssistant, {
      conversationId: "agy-1",
      turns: 1,
      messageId: "step-2",
    });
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
  const st1 = {
    type: "custom",
    id: "st1",
    parentId: "a1",
    customType: AGY_STATE_ENTRY_TYPE,
    data: {
      version: 1,
      kind: "conversation",
      sessionId: "pi-1",
      conversationId: "agy-1",
      cwd: "/work",
      turns: 1,
      lastMessageId: "step-2",
    },
  };
  const u2 = { type: "message", id: "u2", parentId: "st1", message: { role: "user" } };
  const emptyAbortedAgy = {
    type: "message",
    id: "a2-abort",
    parentId: "u2",
    message: {
      role: "assistant",
      provider: "antigravity",
      stopReason: "aborted",
      content: [],
    },
  };
  const emptyErrorAgy = {
    type: "message",
    id: "a2-err",
    parentId: "a2-abort",
    message: {
      role: "assistant",
      provider: "antigravity",
      stopReason: "error",
      content: [],
    },
  };
  const u3 = { type: "message", id: "u3", parentId: "a2-err", message: { role: "user" } };

  // Empty aborted/errored Antigravity assistant entries do not invalidate an active session.
  assert.deepEqual(
    resolveAgyBranchState("pi-1", "/work", [u1, a1, st1, u2, emptyAbortedAgy, emptyErrorAgy, u3]),
    {
      status: "active",
      state: {
        version: 1,
        kind: "conversation",
        sessionId: "pi-1",
        conversationId: "agy-1",
        cwd: "/work",
        turns: 1,
        lastMessageId: "step-2",
      },
    },
  );

  // Tree rewind to st1 followed by empty aborted Antigravity retry still resolves to fork via lastMessageId.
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
  const st2 = {
    type: "custom",
    id: "st2",
    parentId: "a2",
    customType: AGY_STATE_ENTRY_TYPE,
    data: {
      version: 1,
      kind: "conversation",
      sessionId: "pi-1",
      conversationId: "agy-1",
      cwd: "/work",
      turns: 2,
      lastMessageId: "step-4",
    },
  };
  assert.deepEqual(
    resolveAgyBranchState(
      "pi-1",
      "/work",
      [u1, a1, st1, u2, emptyAbortedAgy, u3],
      [u1, a1, st1, u2, a2, st2],
    ),
    {
      status: "fork",
      source: {
        conversationId: "agy-1",
        turns: 1,
        messageId: "step-2",
      },
    },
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
        message: {
          role: "assistant",
          provider: "antigravity",
          stopReason: "toolUse",
          content: [],
        },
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
    {
      callId: "call-1",
      name: "bash",
      isError: false,
      text: "line1\nline2",
    },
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

  // Oversized orphaned tool output preserves the UTF-8 tail and stays within MAX_AGY_PROMPT_BYTES.
  const hugePrefix = "A".repeat(MAX_AGY_PROMPT_BYTES + 10_000);
  const tailMarker = "FINAL_EXIT_LINE_你好";
  const capped = buildOrphanedToolContinuationPrompt(
    [
      {
        callId: "call-big",
        name: "bash",
        isError: false,
        text: `${hugePrefix}\n${tailMarker}`,
      },
    ],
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
