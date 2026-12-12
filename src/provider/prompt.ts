import {
  contentText,
  getCurrentSystemMessage,
  type ImageContent,
  renderSystemMessageUpdate,
  type SystemMessage,
  type TextContent,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import type { AcpContentBlock } from "../acp/client.ts";
import { WRAPPER_TOOL_NAME } from "../bridge/server.ts";
import {
  type BridgedToolMediaItem,
  decodedBase64ByteLength,
  formatMediaSummary,
  MAX_ACP_INLINE_MEDIA_ITEM_BYTES,
  MAX_ACP_INLINE_MEDIA_TOTAL_BYTES,
} from "./media.ts";

export type { BridgedToolMediaItem };
export { WRAPPER_TOOL_NAME };

/**
 * Display-only wrapper tool that replays recorded agy tool results.
 * Intentionally invisible to models: empty description and no prompt snippets.
 */
export const WRAPPER_TOOL_DESCRIPTION = "";

export const BRIDGE_PENDING_TOOL_MESSAGE =
  "Started and still running at tool handoff. Unfinished commands may be cancelled when " +
  "the agy turn ends.";

/** ACP has not reported a final result; the task's lifetime beyond this turn is unknown. */
export const BACKGROUND_ACP_TOOL_MESSAGE = "Still in progress when the turn ended.";

/** Minimal prompt sent when Pi auto-retries after a mid-turn failure following completed tool calls. */
export const RETRY_AFTER_TOOL_CONTINUATION_PROMPT =
  "The previous model response failed after tool execution. Continue from the completed tool results above.";

/** Maximum UTF-8 byte budget allocated to text blocks in a single `session/prompt`. */
export const MAX_AGY_PROMPT_BYTES = 185_000;
const SEEDED_TOOL_RESULT_MAX_CHARS = 2_000;
const SEEDED_TOOL_ARGS_MAX_CHARS = 500;
const COMPACTION_CHECKPOINT_PREFIX =
  "The conversation history before this point was compacted into the following summary:";
const BRANCH_CHECKPOINT_PREFIX =
  "The following is a summary of a branch that this conversation came back from:";
const SEEDED_HISTORY_HEADER =
  "The following <conversation_history> is the prior context of this Pi session. Use it as background context and respond to the user message that follows it.\n\n<conversation_history>\n";
const SEEDED_HISTORY_FOOTER = "\n</conversation_history>";

const OMITTED_SYSTEM_SECTIONS = new Set(["tools", "docs", "skills", "model", "cwd"]);
// Pi puts --system-prompt in preamble and extension promptGuidelines in rules.
// Keep both with the Pi harness, including changes made between turns.
const PI_HARNESS_SECTIONS = new Set(["preamble", "rules", "codemode", "mcp_servers"]);
const DEFAULT_PI_PREAMBLE =
  "You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.";

function omitSection(key: string, value: string | null, omitPi?: boolean): boolean {
  return (
    OMITTED_SYSTEM_SECTIONS.has(key) ||
    (omitPi === true && PI_HARNESS_SECTIONS.has(key)) ||
    (key === "preamble" && value === DEFAULT_PI_PREAMBLE)
  );
}

/**
 * Remove unpaired UTF-16 surrogates so JSON serialization never fails on
 * boundary-truncated text or malformed upstream inputs.
 */
export function sanitizeSurrogates(text: string): string {
  return text.replace(
    /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g,
    "",
  );
}

function omittedImagesPrompt(images: number): string {
  return `(${images} image(s) omitted — this agy request is text-only)`;
}

function omittedMediaPrompt(media: readonly BridgedToolMediaItem[]): string {
  if (media.every((entry) => entry.kind === "image")) {
    return omittedImagesPrompt(media.length);
  }
  return `(${media.length} media attachment(s) omitted — this agy request is text-only)`;
}

/**
 * Forward Pi instructions and project context, without duplicating the tool
 * catalog, skill list, or environment metadata provided through ACP.
 */
export function extractSystemPromptAppend(
  messages: TranscriptContext["messages"],
  options?: { omitPiToolSections?: boolean },
): string | undefined {
  const sys = getCurrentSystemMessage(messages);
  if (!sys) return undefined;

  const parts: string[] = [];
  const seen = new Set<string>();
  const pushUnique = (raw: string | undefined) => {
    const trimmed = raw ? sanitizeSurrogates(raw).trim() : undefined;
    if (!trimmed || seen.has(trimmed)) return;
    seen.add(trimmed);
    parts.push(trimmed);
  };

  pushUnique(contentText(sys.content));
  if (sys.sections) {
    for (const [key, value] of Object.entries(sys.sections)) {
      if (typeof value !== "string" || omitSection(key, value, options?.omitPiToolSections))
        continue;
      pushUnique(value);
    }
  }

  return parts.length > 0 ? parts.join("\n\n") : undefined;
}

/**
 * Extract trailing mid-conversation system updates emitted after the most recent
 * assistant or tool turn, using the same section policy as the initial prompt.
 */
export function extractTrailingSystemPromptUpdate(
  messages: TranscriptContext["messages"],
  options?: { omitPiToolSections?: boolean },
): string | undefined {
  const trailingSystems: SystemMessage[] = [];
  let sawPriorTurn = false;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const msg = messages[i];
    if (!msg) continue;
    if (msg.role === "user") continue;
    if (msg.role === "system") {
      trailingSystems.unshift(msg);
      continue;
    }
    sawPriorTurn = true;
    break;
  }
  if (!sawPriorTurn || trailingSystems.length === 0) {
    return undefined;
  }

  const parts: string[] = [];
  const seen = new Set<string>();
  for (const sys of trailingSystems) {
    const content = sanitizeSurrogates(contentText(sys.content)).trim();
    const filteredSections: Record<string, string | null> = {};
    let sectionCount = 0;
    if (sys.sections) {
      for (const [key, value] of Object.entries(sys.sections)) {
        if (omitSection(key, value, options?.omitPiToolSections)) continue;
        if (value === null) {
          filteredSections[key] = null;
          sectionCount += 1;
        } else if (typeof value === "string") {
          filteredSections[key] = sanitizeSurrogates(value);
          sectionCount += 1;
        }
      }
    }
    if (!content && sectionCount === 0) continue;
    const rendered = sanitizeSurrogates(
      renderSystemMessageUpdate({
        role: "system",
        content,
        ...(sectionCount > 0 ? { sections: filteredSections } : {}),
        timestamp: sys.timestamp,
      }),
    ).trim();
    if (!rendered || seen.has(rendered)) continue;
    seen.add(rendered);
    parts.push(rendered);
  }

  return parts.length > 0 ? parts.join("\n\n") : undefined;
}

const TRUNCATION_NOTICE = "\n...[truncated]";

function truncateUtf8Head(text: string, maxBytes: number): string {
  const clean = sanitizeSurrogates(text);
  if (Buffer.byteLength(clean, "utf8") <= maxBytes) return clean;
  const noticeBytes = Buffer.byteLength(TRUNCATION_NOTICE, "utf8");
  const buf = Buffer.from(clean, "utf8");
  const sliceBytes = maxBytes <= noticeBytes ? Math.max(0, maxBytes) : maxBytes - noticeBytes;
  let slice = buf.subarray(0, sliceBytes).toString("utf8");
  // Trim any trailing replacement char caused by slicing mid-codepoint.
  while (slice.length > 0 && slice.charCodeAt(slice.length - 1) === 0xfffd) {
    slice = slice.slice(0, -1);
  }
  slice = sanitizeSurrogates(slice);
  return maxBytes <= noticeBytes ? slice : `${slice}${TRUNCATION_NOTICE}`;
}

function truncateUtf8Tail(text: string, maxBytes: number): string {
  const clean = sanitizeSurrogates(text);
  if (Buffer.byteLength(clean, "utf8") <= maxBytes) return clean;
  const noticeBytes = Buffer.byteLength(TRUNCATION_NOTICE, "utf8");
  if (maxBytes <= noticeBytes) {
    return sanitizeSurrogates(Buffer.from(clean, "utf8").subarray(0, maxBytes).toString("utf8"));
  }
  const budget = maxBytes - noticeBytes;
  // Walk backwards from char boundary so surrogate pairs / multi-byte UTF-8 stay valid.
  const buf = Buffer.from(clean, "utf8");
  const end = Math.max(0, buf.length);
  const start = Math.max(0, end - budget);
  let slice = buf.subarray(start, end).toString("utf8");
  // Trim any leading replacement char caused by slicing mid-codepoint.
  while (slice.length > 0 && slice.charCodeAt(0) === 0xfffd) {
    slice = slice.slice(1);
  }
  return `${TRUNCATION_NOTICE.trimStart()}\n${sanitizeSurrogates(slice)}`;
}

/** Project the live turn once, whether or not it will be prefixed by history. */
function collectTrailingPrompt(
  messages: TranscriptContext["messages"],
  options?: {
    maxBytes?: number;
    allowImages?: boolean;
    trailingPrompt?: readonly AcpContentBlock[];
  },
) {
  let start = messages.length;
  while (start > 0) {
    const role = messages[start - 1].role;
    if (role !== "user" && role !== "system") break;
    start--;
  }

  const text: string[] = [];
  const blocks: AcpContentBlock[] = [];
  let omitted = 0;
  const add = (block: AcpContentBlock) => {
    if (block.type === "text") {
      if (block.text.trim()) text.push(block.text);
    } else if (block.type === "image") {
      if (options?.allowImages === false) omitted++;
      else blocks.push({ type: "image", data: block.data, mimeType: block.mimeType });
    } else {
      blocks.push(block);
    }
  };

  if (options?.trailingPrompt) {
    for (const block of options.trailingPrompt) add(block);
  } else {
    for (let i = start; i < messages.length; i++) {
      const msg = messages[i];
      if (msg.role !== "user") continue;
      if (typeof msg.content === "string") {
        add({ type: "text", text: msg.content });
      } else {
        for (const part of msg.content) add(part);
      }
    }
  }
  if (omitted) text.push(omittedImagesPrompt(omitted));
  if (text.length) {
    const joined = text.join("\n\n");
    const truncate = joined.trimStart().startsWith("/") ? truncateUtf8Head : truncateUtf8Tail;
    blocks.unshift({
      type: "text",
      text: truncate(joined, options?.maxBytes ?? MAX_AGY_PROMPT_BYTES),
    });
  }
  return { start, blocks };
}

export function extractTrailingUserPrompt(
  messages: TranscriptContext["messages"],
  options?: { maxBytes?: number; allowImages?: boolean },
): AcpContentBlock[] {
  return collectTrailingPrompt(messages, options).blocks;
}

// Keep both the initial context and the final diagnostic when rebuilding large logs.
function shortenToolText(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  const half = Math.floor(maxChars / 2);
  return sanitizeSurrogates(`${text.slice(0, half)}${TRUNCATION_NOTICE}\n${text.slice(-half)}`);
}

function extractUserMessageTextAndImages(
  msg: Extract<TranscriptContext["messages"][number], { role: "user" }>,
): { text: string; imageCount: number } {
  if (typeof msg.content === "string") {
    return { text: msg.content.trim(), imageCount: 0 };
  }
  const textParts: string[] = [];
  let imageCount = 0;
  for (const part of msg.content) {
    if (part.type === "text") {
      if (part.text.trim()) textParts.push(part.text);
    } else if (part.type === "image") {
      imageCount += 1;
    }
  }
  return { text: textParts.join("\n\n").trim(), imageCount };
}

function serializePriorMessage(
  msg: TranscriptContext["messages"][number],
  compact: boolean,
): string[] {
  if (msg.role === "user") {
    const { text, imageCount } = extractUserMessageTextAndImages(msg);
    const parts = [text, imageCount > 0 ? `[${imageCount} image(s) in prior turn]` : ""]
      .filter(Boolean)
      .join("\n\n");
    return parts ? [`[User]:\n${parts}`] : [];
  }

  if (msg.role === "assistant") {
    if (msg.stopReason === "aborted" || msg.stopReason === "error") {
      return [];
    }
    const items: string[] = [];
    const textParts: string[] = [];
    const toolCalls: string[] = [];
    for (const block of msg.content) {
      if (block.type === "text" && block.text.trim()) {
        textParts.push(block.text);
      } else if (block.type === "toolCall") {
        let serializedArgs = "{}";
        try {
          serializedArgs = JSON.stringify(block.arguments ?? {});
        } catch {
          serializedArgs = "{}";
        }
        const args = compact
          ? shortenToolText(serializedArgs, SEEDED_TOOL_ARGS_MAX_CHARS)
          : serializedArgs;
        toolCalls.push(`${block.name}(${args})`);
      }
    }
    if (textParts.length > 0) {
      items.push(`[Assistant]:\n${textParts.join("\n\n")}`);
    }
    if (toolCalls.length > 0) {
      items.push(`[Assistant tool calls]: ${toolCalls.join("; ")}`);
    }
    return items;
  }

  if (msg.role === "toolResult") {
    const textParts: string[] = [];
    let imageCount = 0;
    for (const part of msg.content) {
      if (part.type === "text" && part.text.trim()) {
        textParts.push(part.text);
      } else if (part.type === "image") {
        imageCount += 1;
      }
    }
    const body = [
      textParts.join("\n"),
      imageCount > 0 ? `[${imageCount} image(s) in prior tool result]` : "",
    ]
      .filter(Boolean)
      .join("\n");
    if (!body) return [];
    const bounded = compact ? shortenToolText(body, SEEDED_TOOL_RESULT_MAX_CHARS) : body;
    const status = msg.isError ? ", error" : "";
    return [`[Tool result (${msg.toolName}${status})]:\n${bounded}`];
  }

  return [];
}

/**
 * Attach optional custom system context while staying within the UTF-8 byte ceiling.
 * When the first text block starts with `/` (an `agy` slash command or skill), keep it
 * in block 0 untouched and append `customSystemContext` as a second text block so
 * `agy` still expands the leading command natively.
 */
export function prependSystemContext(
  blocks: readonly AcpContentBlock[],
  customSystemContext: string | undefined,
  maxBytes = MAX_AGY_PROMPT_BYTES,
): AcpContentBlock[] {
  const customSys = customSystemContext
    ? sanitizeSurrogates(customSystemContext).trim()
    : undefined;
  if (!customSys) return [...blocks];
  const out = [...blocks];
  const firstTextIdx = out.findIndex((block) => block.type === "text");
  if (firstTextIdx >= 0 && out[firstTextIdx]?.type === "text") {
    const firstText = sanitizeSurrogates(out[firstTextIdx].text);
    if (firstText.trimStart().startsWith("/")) {
      const firstBytes = Buffer.byteLength(firstText, "utf8");
      if (firstBytes >= maxBytes) {
        out[firstTextIdx] = { type: "text", text: truncateUtf8Head(firstText, maxBytes) };
      } else {
        out[firstTextIdx] = { type: "text", text: firstText };
        const trailingText = truncateUtf8Tail(customSys, maxBytes - firstBytes);
        if (trailingText) {
          out.splice(firstTextIdx + 1, 0, { type: "text", text: trailingText });
        }
      }
    } else {
      out[firstTextIdx] = {
        type: "text",
        text: truncateUtf8Tail(`${customSys}\n\n${firstText}`, maxBytes),
      };
    }
  } else {
    out.unshift({ type: "text", text: truncateUtf8Tail(customSys, maxBytes) });
  }
  return out;
}

/** Prefer the complete Pi transcript. On overflow keep the checkpoint and newest entries. */
function serializeHistory(messages: TranscriptContext["messages"], budget: number): string {
  const first = messages[0];
  const text = first?.role === "user" ? extractUserMessageTextAndImages(first).text : "";
  const checkpoint =
    text.startsWith(COMPACTION_CHECKPOINT_PREFIX) || text.startsWith(BRANCH_CHECKPOINT_PREFIX)
      ? text
      : "";
  const start = checkpoint ? 1 : 0;
  const full = checkpoint ? [checkpoint] : [];
  let bytes = Buffer.byteLength(checkpoint);
  for (let i = start; i < messages.length && bytes <= budget; i++) {
    for (const item of serializePriorMessage(messages[i], false)) {
      bytes += Buffer.byteLength(item) + (full.length ? 2 : 0);
      full.push(item);
    }
  }
  if (bytes <= budget) return full.join("\n\n");
  if (budget <= 64) return "";

  // Walk backwards so a very long session doesn't need a second full serialization.
  const summary = truncateUtf8Tail(
    checkpoint,
    messages.length > start ? Math.floor(budget * 0.6) : budget,
  );
  let remaining = budget - (summary ? Buffer.byteLength(summary) + 2 : 0);
  const marker = "[...earlier turns omitted...]";
  const markerBytes = Buffer.byteLength(marker) + 2;
  const kept: string[] = [];

  history: for (let i = messages.length - 1; i >= start; i--) {
    const items = serializePriorMessage(messages[i], true);
    for (let j = items.length - 1; j >= 0; j--) {
      const item = items[j];
      const cost = Buffer.byteLength(item) + (kept.length ? 2 : 0);
      const reserve = i > start || j > 0 ? markerBytes : 0;
      if (cost + reserve > remaining) {
        if (!kept.length && remaining > markerBytes + 32) {
          kept.push(truncateUtf8Tail(item, remaining - markerBytes));
        }
        if (remaining >= markerBytes) kept.push(marker);
        break history;
      }
      kept.push(item);
      remaining -= cost;
    }
  }
  if (summary) kept.push(summary);
  return kept.reverse().join("\n\n");
}

/** Seed a fresh ACP session after compaction, branching or a provider change. */
export function buildSeededSessionPrompt(
  messages: TranscriptContext["messages"],
  options?: {
    maxBytes?: number;
    allowImages?: boolean;
    trailingPrompt?: readonly AcpContentBlock[];
  },
): AcpContentBlock[] {
  const { start, blocks } = collectTrailingPrompt(messages, options);
  if (!start) return blocks;

  const live = blocks[0]?.type === "text" ? blocks[0].text : "";
  const maxBytes = options?.maxBytes ?? MAX_AGY_PROMPT_BYTES;
  // Slash commands stay in a separate block, without a joining blank line.
  const separator = live && !live.trimStart().startsWith("/") ? "\n\n" : "";
  const budget =
    maxBytes -
    Buffer.byteLength(live) -
    Buffer.byteLength(SEEDED_HISTORY_HEADER + SEEDED_HISTORY_FOOTER + separator);
  if (budget <= 0) return blocks;
  const prior = messages.slice(0, start).filter((msg) => msg.role !== "system");
  const history = serializeHistory(prior, budget);
  if (!history) return blocks;
  return prependSystemContext(
    blocks,
    SEEDED_HISTORY_HEADER + history + SEEDED_HISTORY_FOOTER,
    maxBytes,
  );
}

export interface CollectedToolResult {
  callId: string;
  name: string;
  content: (TextContent | ImageContent)[];
  isError: boolean;
}

export interface BridgedToolMediaBatch {
  callId: string;
  name: string;
  label?: string;
  media: BridgedToolMediaItem[];
}

/**
 * Partition a bridged tool result (plus any staged non-image media) into
 * text-only MCP content and an optional media batch for inline ACP
 * `session/prompt` continuation.
 */
export function splitToolResultMedia(
  item: CollectedToolResult,
  options?: {
    allowMedia?: boolean;
    label?: string;
    stagedMedia?: BridgedToolMediaItem;
  },
): { mcpContent: (TextContent | ImageContent)[]; mediaBatch?: BridgedToolMediaBatch } {
  const textBlocks: TextContent[] = [];
  const media: BridgedToolMediaItem[] = [];

  for (const part of item.content) {
    if (part.type === "text") {
      textBlocks.push(part);
    } else if (part.type === "image") {
      media.push({
        block: { type: "image", data: part.data, mimeType: part.mimeType },
        mimeType: part.mimeType,
        byteLength: decodedBase64ByteLength(part.data),
        kind: "image",
      });
    }
  }
  // Later Pi hooks may redact or reject the read after the attachment was staged.
  const staged = options?.stagedMedia;
  if (
    staged &&
    staged.kind !== "image" &&
    item.name === "read" &&
    !item.isError &&
    item.content.length === 1 &&
    textBlocks[0]?.text === formatMediaSummary(staged.kind, staged.mimeType, staged.byteLength)
  ) {
    media.push(staged);
  }

  if (media.length === 0) {
    return { mcpContent: item.content };
  }

  if (options?.allowMedia === false) {
    return {
      mcpContent: [...textBlocks, { type: "text", text: omittedMediaPrompt(media) }],
    };
  }

  const allImages = media.every((entry) => entry.kind === "image");
  const mimeSummary = [...new Set(media.map((entry) => entry.mimeType))].join(", ");
  const handoffText = allImages
    ? `[${media.length} image attachment(s) (${mimeSummary}) delivered inline in the immediate continuation message — inspect the attached image(s) directly without calling ${item.name} again.]`
    : `[${media.length} media attachment(s) (${mimeSummary}) delivered inline in the immediate continuation message — inspect the attached media directly without calling ${item.name} again.]`;
  return {
    mcpContent: [...textBlocks, { type: "text", text: handoffText }],
    mediaBatch: {
      callId: item.callId,
      name: item.name,
      ...(options?.label ? { label: options.label } : {}),
      media,
    },
  };
}

function acpBlockMediaBytes(block: AcpContentBlock): number {
  if (block.type === "image" || block.type === "audio") {
    return decodedBase64ByteLength(block.data);
  }
  if (block.type === "resource" && "blob" in block.resource) {
    return decodedBase64ByteLength(block.resource.blob);
  }
  return 0;
}

/**
 * Build an ACP `session/prompt` payload carrying bridged tool media results
 * in execution order, enforcing ACP inline byte ceilings and optionally merging
 * any trailing user steering prompt.
 */
export function buildToolMediaContinuationPrompt(
  batches: readonly BridgedToolMediaBatch[],
  trailingPrompt?: readonly AcpContentBlock[],
  options?: { maxBytes?: number; maxItemBytes?: number; maxTotalMediaBytes?: number },
): AcpContentBlock[] {
  if (batches.length === 0) {
    return trailingPrompt ? [...trailingPrompt] : [];
  }

  const maxItemBytes = options?.maxItemBytes ?? MAX_ACP_INLINE_MEDIA_ITEM_BYTES;
  const maxTotalMediaBytes = options?.maxTotalMediaBytes ?? MAX_ACP_INLINE_MEDIA_TOTAL_BYTES;

  const trailingTextParts: string[] = [];
  const trailingMedia: AcpContentBlock[] = [];
  let totalMediaBytes = 0;
  for (const block of trailingPrompt ?? []) {
    if (block.type === "text") {
      if (block.text.trim()) trailingTextParts.push(block.text);
    } else {
      trailingMedia.push(block);
      totalMediaBytes += acpBlockMediaBytes(block);
    }
  }

  const itemLines: string[] = [];
  const toolMediaBlocks: AcpContentBlock[] = [];
  let allImages = true;
  let omittedCount = 0;
  for (const batch of batches) {
    const target = batch.label ? ` (${JSON.stringify(batch.label)})` : "";
    for (const entry of batch.media) {
      if (entry.kind !== "image") {
        allImages = false;
      }
      if (entry.byteLength > maxItemBytes) {
        omittedCount += 1;
        itemLines.push(
          `- ${batch.name}${target} — ${entry.mimeType} omitted (exceeds 20 MB per-file inline media limit)`,
        );
        continue;
      }
      if (totalMediaBytes + entry.byteLength > maxTotalMediaBytes) {
        omittedCount += 1;
        itemLines.push(
          `- ${batch.name}${target} — ${entry.mimeType} omitted (exceeds 30 MB per-prompt inline media limit; read files separately in smaller batches)`,
        );
        continue;
      }
      totalMediaBytes += entry.byteLength;
      toolMediaBlocks.push(entry.block);
      itemLines.push(`${toolMediaBlocks.length}. ${batch.name}${target} — ${entry.mimeType}`);
    }
  }

  const header =
    allImages && omittedCount === 0
      ? "[Bridged tool image result(s) attached in order:"
      : toolMediaBlocks.length === 0
        ? "[Bridged tool media result(s):"
        : "[Bridged tool media result(s) attached in order:";
  const footer =
    allImages && omittedCount === 0
      ? "Continue the current turn using these attached image(s); do not re-call the tool for the same image(s).]"
      : toolMediaBlocks.length === 0
        ? "None of the media attachments could be included inline because of the Antigravity ACP inline media size limits; use smaller files or bash extraction instead.]"
        : "Continue the current turn using these attached media items; do not re-call the tool for the same media.]";
  const manifestText = [header, ...itemLines, footer].join("\n");

  const maxBytes = options?.maxBytes ?? MAX_AGY_PROMPT_BYTES;
  const boundedText = truncateUtf8Tail([manifestText, ...trailingTextParts].join("\n\n"), maxBytes);
  return [{ type: "text", text: boundedText }, ...toolMediaBlocks, ...trailingMedia];
}

export interface OrphanedToolResult {
  callId: string;
  name: string;
  label?: string;
  text: string;
  isError: boolean;
}

/**
 * Build an ACP `session/prompt` payload delivering bridged Pi tool results whose
 * original MCP HTTP request disconnected or timed out while Pi was still executing,
 * optionally followed by inline media attachments and any trailing steering prompt.
 */
export function buildOrphanedToolContinuationPrompt(
  results: readonly OrphanedToolResult[],
  mediaBatches?: readonly BridgedToolMediaBatch[],
  trailingPrompt?: readonly AcpContentBlock[],
  options?: { maxBytes?: number; maxItemBytes?: number; maxTotalMediaBytes?: number },
): AcpContentBlock[] {
  if (results.length === 0) {
    return buildToolMediaContinuationPrompt(mediaBatches ?? [], trailingPrompt, options);
  }

  const trailingBlocks =
    mediaBatches && mediaBatches.length > 0
      ? buildToolMediaContinuationPrompt(mediaBatches, trailingPrompt, options)
      : (trailingPrompt ?? []);

  const trailingTextParts: string[] = [];
  const trailingMedia: AcpContentBlock[] = [];
  for (const block of trailingBlocks) {
    if (block.type === "text") {
      if (block.text.trim()) trailingTextParts.push(block.text.trim());
    } else {
      trailingMedia.push(block);
    }
  }

  const maxBytes = options?.maxBytes ?? MAX_AGY_PROMPT_BYTES;
  const trailingSection = trailingTextParts.join("\n\n");
  const trailingBytes = trailingSection ? Buffer.byteLength(trailingSection, "utf8") + 2 : 0;

  const header =
    "[Bridged Pi tool result(s) completed after the previous MCP call disconnected or timed out:]";
  const footer =
    "Continue the current turn using the completed tool result(s) above; do not re-run the completed tool call(s).";

  const prefixes = results.map((entry, idx) => {
    const target = entry.label ? ` (${JSON.stringify(entry.label)})` : "";
    const status = entry.isError ? "error" : "completed";
    return `${idx + 1}. ${entry.name}${target} [${status}]:\n`;
  });
  const overheadBytes =
    Buffer.byteLength(`${header}\n${footer}`, "utf8") +
    prefixes.reduce((sum, prefix) => sum + Buffer.byteLength(prefix, "utf8") + 2, 0);
  const perItemBudget = Math.max(
    64,
    Math.floor((maxBytes - trailingBytes - overheadBytes) / results.length),
  );

  const itemLines = results.map((entry, idx) => {
    const trimmed = entry.text.trim();
    const body = trimmed ? truncateUtf8Tail(trimmed, perItemBudget) : "(no output)";
    return `${prefixes[idx]}${body}`;
  });

  const orphanedSection = [header, ...itemLines, footer].join("\n");
  const combinedText = [orphanedSection, trailingSection].filter(Boolean).join("\n\n");
  const boundedText = truncateUtf8Tail(combinedText, maxBytes);
  return [{ type: "text", text: boundedText }, ...trailingMedia];
}

function hasMeaningfulUserContent(
  msg: Extract<TranscriptContext["messages"][number], { role: "user" }>,
): boolean {
  if (typeof msg.content === "string") {
    return msg.content.trim().length > 0;
  }
  for (const part of msg.content) {
    if (part.type === "text" && part.text.trim().length > 0) return true;
    if (part.type === "image") return true;
  }
  return false;
}

/**
 * True only when the trailing non-system messages since the last assistant
 * turn are `toolResult`s with no subsequent meaningful `user` message (such as
 * a mid-turn steering prompt).
 */
export function isContinuationAfterToolUse(messages: TranscriptContext["messages"]): boolean {
  let sawToolResult = false;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const msg = messages[i];
    if (!msg || msg.role === "system") continue;
    if (msg.role === "user") {
      if (hasMeaningfulUserContent(msg)) return false;
      continue;
    }
    if (msg.role === "toolResult") {
      sawToolResult = true;
      continue;
    }
    if (msg.role === "assistant") return sawToolResult;
  }
  return sawToolResult;
}

/**
 * Collect matching trailing `toolResult` messages (skipping `system` entries)
 * since the last assistant turn so pending bridged MCP calls can resolve cleanly.
 */
export function collectTurnToolResults(
  messages: TranscriptContext["messages"],
  pendingCallIds: ReadonlySet<string>,
): CollectedToolResult[] {
  if (pendingCallIds.size === 0) return [];
  const collected: CollectedToolResult[] = [];
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const msg = messages[i];
    if (msg.role === "system" || msg.role === "user") continue;
    if (msg.role !== "toolResult") break;
    if (!pendingCallIds.has(msg.toolCallId)) continue;
    collected.unshift({
      callId: msg.toolCallId,
      name: msg.toolName,
      content: msg.content,
      isError: Boolean(msg.isError),
    });
  }
  return collected;
}
