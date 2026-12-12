import { type FileHandle, open } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { AcpContentBlock } from "../acp/client.ts";

/** Per-attachment decoded byte ceiling enforced by `agy` ACP `session/prompt`. */
export const MAX_ACP_INLINE_MEDIA_ITEM_BYTES = 20 * 1024 * 1024;
/** Total inline media decoded byte ceiling per ACP `session/prompt`. */
export const MAX_ACP_INLINE_MEDIA_TOTAL_BYTES = 30 * 1024 * 1024;

export type BridgedMediaKind = "image" | "audio" | "video" | "pdf";

export interface BridgedToolMediaItem {
  block: Exclude<AcpContentBlock, { type: "text" }>;
  mimeType: string;
  byteLength: number;
  kind: BridgedMediaKind;
}

export type LoadedReadMediaResult =
  | { status: "ok"; item: BridgedToolMediaItem; summary: string }
  | {
      status: "oversized";
      mimeType: string;
      byteLength: number;
      kind: Exclude<BridgedMediaKind, "image">;
      summary: string;
    };

const MEDIA_EXTENSIONS = new Set([
  ".pdf",
  ".mp3",
  ".wav",
  ".ogg",
  ".oga",
  ".opus",
  ".flac",
  ".aac",
  ".m4a",
  ".aif",
  ".aiff",
  ".weba",
  ".mp4",
  ".m4v",
  ".mov",
  ".webm",
  ".mkv",
  ".avi",
  ".mpeg",
  ".mpg",
  ".3gp",
  ".ogv",
]);

const ISO_IMAGE_BRANDS = new Set(["avif", "avis", "heic", "heix", "hevc", "hevx", "mif1", "msf1"]);

const HEADER_SNIFF_BYTES = 64;
const UNICODE_SPACES = /[\u00A0\u2000-\u200A\u202F\u205F\u3000]/g;

/** Exact decoded byte length of a standard base64 string (without whitespace). */
export function decodedBase64ByteLength(base64: string): number {
  const len = base64.length;
  if (len === 0) return 0;
  let padding = 0;
  if (base64.endsWith("==")) {
    padding = 2;
  } else if (base64.endsWith("=")) {
    padding = 1;
  }
  return Math.max(0, Math.floor((len * 3) / 4) - padding);
}

function normalizeCandidatePath(rawPath: string): string {
  let normalized = rawPath.replace(UNICODE_SPACES, " ");
  if (normalized.startsWith("@")) {
    normalized = normalized.slice(1);
  }
  const home = homedir();
  if (normalized === "~") {
    normalized = home;
  } else if (
    normalized.startsWith("~/") ||
    (process.platform === "win32" && normalized.startsWith("~\\"))
  ) {
    normalized = path.join(home, normalized.slice(2));
  }
  if (normalized.startsWith("file://")) {
    try {
      return fileURLToPath(normalized);
    } catch {
      return normalized;
    }
  }
  return normalized;
}

/**
 * Fast-path gate evaluated before touching the filesystem so ordinary text/code
 * reads incur zero extra syscalls.
 */
export function isCandidateMediaRead(filePath: string, firstText?: string): boolean {
  const normalized = normalizeCandidatePath(filePath);
  const ext = path.extname(normalized).toLowerCase();
  if (MEDIA_EXTENSIONS.has(ext)) {
    return true;
  }
  return Boolean(firstText?.startsWith("%PDF-"));
}

function asciiAt(bytes: Uint8Array, start: number, len: number): string {
  return Buffer.from(bytes.buffer, bytes.byteOffset + start, len).toString("latin1");
}

/**
 * Identify non-image multimodal media strictly from magic bytes at file offset 0
 * (using extension only to disambiguate containers such as Ogg, ISO BMFF, EBML, or ID3).
 */
export function detectMediaFromHeader(
  header: Uint8Array,
  ext: string,
): { mimeType: string; kind: Exclude<BridgedMediaKind, "image"> } | undefined {
  const lowerExt = ext.toLowerCase();

  // PDF: `%PDF-` strictly at offset 0.
  if (header.length >= 5 && asciiAt(header, 0, 5) === "%PDF-") {
    return { mimeType: "application/pdf", kind: "pdf" };
  }

  // RIFF containers: WAV and AVI.
  if (header.length >= 12 && asciiAt(header, 0, 4) === "RIFF") {
    const form = asciiAt(header, 8, 4);
    if (form === "WAVE") return { mimeType: "audio/wav", kind: "audio" };
    if (form === "AVI ") return { mimeType: "video/x-msvideo", kind: "video" };
  }

  // AIFF / AIFC.
  if (header.length >= 12 && asciiAt(header, 0, 4) === "FORM") {
    const form = asciiAt(header, 8, 4);
    if (form === "AIFF" || form === "AIFC") {
      return { mimeType: "audio/aiff", kind: "audio" };
    }
  }

  // FLAC.
  if (header.length >= 4 && asciiAt(header, 0, 4) === "fLaC") {
    return { mimeType: "audio/flac", kind: "audio" };
  }

  // Ogg container.
  if (header.length >= 4 && asciiAt(header, 0, 4) === "OggS") {
    return lowerExt === ".ogv"
      ? { mimeType: "video/ogg", kind: "video" }
      : { mimeType: "audio/ogg", kind: "audio" };
  }

  // ISO Base Media (`ftyp` box): MP4, M4A, MOV, 3GP — explicitly excluding HEIF/AVIF images.
  if (header.length >= 12 && asciiAt(header, 4, 4) === "ftyp") {
    const brand = asciiAt(header, 8, 4);
    const brandLower = brand.toLowerCase();
    if (ISO_IMAGE_BRANDS.has(brandLower)) {
      return undefined;
    }
    if (brand === "M4A " || brand === "M4B " || brand === "F4A " || lowerExt === ".m4a") {
      return { mimeType: "audio/mp4", kind: "audio" };
    }
    if (brand === "qt  " || lowerExt === ".mov") {
      return { mimeType: "video/quicktime", kind: "video" };
    }
    if (brandLower.startsWith("3gp") || brandLower.startsWith("3g2") || lowerExt === ".3gp") {
      return { mimeType: "video/3gpp", kind: "video" };
    }
    return { mimeType: "video/mp4", kind: "video" };
  }

  // EBML (WebM / Matroska).
  if (
    header.length >= 4 &&
    header[0] === 0x1a &&
    header[1] === 0x45 &&
    header[2] === 0xdf &&
    header[3] === 0xa3
  ) {
    const ascii = asciiAt(header, 0, header.length).toLowerCase();
    if (lowerExt === ".weba") return { mimeType: "audio/webm", kind: "audio" };
    if (ascii.includes("webm") || lowerExt === ".webm") {
      return { mimeType: "video/webm", kind: "video" };
    }
    if (ascii.includes("matroska") || lowerExt === ".mkv") {
      return { mimeType: "video/x-matroska", kind: "video" };
    }
  }

  // MPEG Program Stream / Video elementary sequence start code.
  if (
    header.length >= 4 &&
    header[0] === 0x00 &&
    header[1] === 0x00 &&
    header[2] === 0x01 &&
    (header[3] === 0xba || header[3] === 0xb3)
  ) {
    return { mimeType: "video/mpeg", kind: "video" };
  }

  // ID3v2 header.
  if (header.length >= 3 && asciiAt(header, 0, 3) === "ID3") {
    return lowerExt === ".aac"
      ? { mimeType: "audio/aac", kind: "audio" }
      : { mimeType: "audio/mpeg", kind: "audio" };
  }

  // ADTS AAC frame sync (check before MP3 raw sync, since ADTS uses layer bits `00`).
  if (
    header.length >= 4 &&
    header[0] === 0xff &&
    (header[1] & 0xf6) === 0xf0 &&
    (header[2] & 0x3c) !== 0x3c
  ) {
    return { mimeType: "audio/aac", kind: "audio" };
  }

  // MP3 raw frame sync (valid MPEG version != 01, Layer III `01`, valid bitrate/sample-rate indices).
  if (
    header.length >= 4 &&
    header[0] === 0xff &&
    (header[1] & 0xe0) === 0xe0 &&
    (header[1] & 0x18) !== 0x08 &&
    (header[1] & 0x06) === 0x02 &&
    (header[2] & 0xf0) !== 0xf0 &&
    (header[2] & 0x0c) !== 0x0c
  ) {
    return { mimeType: "audio/mpeg", kind: "audio" };
  }

  return undefined;
}

function formatByteSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatMediaSummary(
  kind: Exclude<BridgedMediaKind, "image">,
  mimeType: string,
  byteLength: number,
  oversized = false,
): string {
  const noun = kind === "pdf" ? "PDF" : kind;
  const base = `Read ${noun} file [${mimeType}] (${formatByteSize(byteLength)})`;
  if (!oversized) return base;
  return `${base} — exceeds Antigravity ACP 20 MB per-file inline media limit; use bash to inspect or extract smaller portions.`;
}

async function openLocalReadTarget(
  rawPath: string,
  cwd: string,
): Promise<{ handle: FileHandle; resolvedPath: string } | undefined> {
  const normalized = normalizeCandidatePath(rawPath);
  if (!normalized) return undefined;
  const base = path.resolve(cwd, normalized);
  const amPmVariant = base.replace(/ (AM|PM)\./gi, "\u202F$1.");
  const nfdVariant = base.normalize("NFD");
  const curlyVariant = base.replace(/'/g, "\u2019");
  const nfdCurlyVariant = nfdVariant.replace(/'/g, "\u2019");
  const candidates = [...new Set([base, amPmVariant, nfdVariant, curlyVariant, nfdCurlyVariant])];

  for (const candidate of candidates) {
    try {
      const handle = await open(candidate, "r");
      return { handle, resolvedPath: candidate };
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code === "ENOENT") {
        continue;
      }
      return undefined;
    }
  }
  return undefined;
}

async function readHandleBounded(
  handle: FileHandle,
  maxBytes: number,
): Promise<Buffer | undefined> {
  const chunks: Buffer[] = [];
  let position = 0;
  const limit = maxBytes + 1;
  while (position < limit) {
    const chunkSize = Math.min(64 * 1024, limit - position);
    const chunk = Buffer.allocUnsafe(chunkSize);
    const { bytesRead } = await handle.read(chunk, 0, chunkSize, position);
    if (bytesRead <= 0) break;
    position += bytesRead;
    if (position > maxBytes) {
      return undefined;
    }
    chunks.push(bytesRead === chunkSize ? chunk : chunk.subarray(0, bytesRead));
  }
  return chunks.length === 1 && chunks[0] ? chunks[0] : Buffer.concat(chunks);
}

async function openAndSniffMedia(
  rawPath: string,
  cwd: string,
  options?: { firstText?: string; minBytes?: number },
): Promise<
  | {
      handle: FileHandle;
      resolvedPath: string;
      size: number;
      detected: { mimeType: string; kind: Exclude<BridgedMediaKind, "image"> };
    }
  | undefined
> {
  if (!isCandidateMediaRead(rawPath, options?.firstText)) {
    return undefined;
  }

  const opened = await openLocalReadTarget(rawPath, cwd);
  if (!opened) return undefined;

  const { handle, resolvedPath } = opened;
  try {
    const stats = await handle.stat();
    if (!stats.isFile() || stats.size < (options?.minBytes ?? 1)) {
      await handle.close().catch(() => {});
      return undefined;
    }

    const header = Buffer.allocUnsafe(Math.min(HEADER_SNIFF_BYTES, stats.size));
    const { bytesRead } = await handle.read(header, 0, header.length, 0);
    if (bytesRead <= 0) {
      await handle.close().catch(() => {});
      return undefined;
    }

    const detected = detectMediaFromHeader(
      header.subarray(0, bytesRead),
      path.extname(resolvedPath).toLowerCase(),
    );
    if (!detected) {
      await handle.close().catch(() => {});
      return undefined;
    }

    return { handle, resolvedPath, size: stats.size, detected };
  } catch (err) {
    await handle.close().catch(() => {});
    throw err;
  }
}

/**
 * Pre-flight check for `tool_call` before Pi's `read` tool executes: rejects
 * verified PDF/audio/video files above the ACP 20 MB ceiling without streaming
 * hundreds of megabytes through Pi's UTF-8 text decoder.
 */
export async function probeOversizedReadMedia(
  rawPath: string,
  cwd: string,
  options?: { maxItemBytes?: number },
): Promise<string | undefined> {
  const maxItemBytes = options?.maxItemBytes ?? MAX_ACP_INLINE_MEDIA_ITEM_BYTES;
  const sniffed = await openAndSniffMedia(rawPath, cwd, { minBytes: maxItemBytes + 1 });
  if (!sniffed) return undefined;
  try {
    return formatMediaSummary(sniffed.detected.kind, sniffed.detected.mimeType, sniffed.size, true);
  } finally {
    await sniffed.handle.close().catch(() => {});
  }
}

/**
 * Inspect and load a PDF, audio, or video file after Pi's `read` tool succeeded,
 * without touching non-media or remote files.
 */
export async function loadReadToolMedia(
  rawPath: string,
  cwd: string,
  options?: { firstText?: string; maxItemBytes?: number },
): Promise<LoadedReadMediaResult | undefined> {
  const sniffed = await openAndSniffMedia(rawPath, cwd, { firstText: options?.firstText });
  if (!sniffed) return undefined;

  const { handle, resolvedPath, size, detected } = sniffed;
  try {
    const maxItemBytes = options?.maxItemBytes ?? MAX_ACP_INLINE_MEDIA_ITEM_BYTES;
    if (size > maxItemBytes) {
      return {
        status: "oversized",
        mimeType: detected.mimeType,
        byteLength: size,
        kind: detected.kind,
        summary: formatMediaSummary(detected.kind, detected.mimeType, size, true),
      };
    }

    const buf = await readHandleBounded(handle, maxItemBytes);
    if (!buf) {
      return {
        status: "oversized",
        mimeType: detected.mimeType,
        byteLength: maxItemBytes + 1,
        kind: detected.kind,
        summary: formatMediaSummary(detected.kind, detected.mimeType, maxItemBytes + 1, true),
      };
    }

    const data = buf.toString("base64");
    const block: Exclude<AcpContentBlock, { type: "text" }> =
      detected.kind === "audio"
        ? { type: "audio", data, mimeType: detected.mimeType }
        : {
            type: "resource",
            resource: {
              uri: pathToFileURL(resolvedPath).href,
              mimeType: detected.mimeType,
              blob: data,
            },
          };

    return {
      status: "ok",
      item: {
        block,
        mimeType: detected.mimeType,
        byteLength: buf.byteLength,
        kind: detected.kind,
      },
      summary: formatMediaSummary(detected.kind, detected.mimeType, buf.byteLength),
    };
  } finally {
    await handle.close().catch(() => {});
  }
}
