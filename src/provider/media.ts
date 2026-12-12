import type { BigIntStats } from "node:fs";
import { type FileHandle, open } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createReadTool } from "@earendil-works/pi-coding-agent";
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

type ReadMedia =
  | { status: "ready"; version: string }
  | { status: "oversized"; summary: string }
  | { status: "ok"; item: BridgedToolMediaItem; summary: string };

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

export function formatMediaSummary(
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

function fileVersion(s: BigIntStats): string {
  return `${s.dev}:${s.ino}:${s.size}:${s.mtimeNs}:${s.ctimeNs}`;
}

// Use Pi's own UTF-8 decoding and truncation rules on the bytes we're about to send.
async function matchesReadPreview(buf: Buffer, rawPath: string, cwd: string, text: string) {
  const read = createReadTool(cwd, {
    operations: {
      access: async () => {},
      readFile: async () => buf,
      async *createReadStream() {
        for (let i = 0; i < buf.length; i += 65536) yield buf.subarray(i, i + 65536);
      },
    },
  });
  const { content } = await read.execute("media-preview", { path: rawPath });
  return content[0]?.type === "text" && content[0].text === text;
}

/** Probe the header before Pi reads; only load bytes after a successful, matching read. */
export async function inspectReadMedia(
  rawPath: string,
  cwd: string,
  preview?: { text: string; version?: string },
): Promise<ReadMedia | undefined> {
  const opened = await openLocalReadTarget(rawPath, cwd);
  if (!opened) return;

  const { handle, resolvedPath } = opened;
  try {
    const stats = await handle.stat({ bigint: true });
    const size = Number(stats.size);
    if (!stats.isFile() || size < 1) return;
    const version = fileVersion(stats);
    if (preview?.version && preview.version !== version) return;

    const oversized = size > MAX_ACP_INLINE_MEDIA_ITEM_BYTES;
    if (preview && !preview.version && !oversized && size !== Buffer.byteLength(preview.text))
      return;
    // Bound reads by the original size even if the file grows underneath us.
    const length = preview && !oversized ? size : Math.min(HEADER_SNIFF_BYTES, size);
    const buf = Buffer.allocUnsafe(length);
    for (let pos = 0; pos < length; ) {
      const { bytesRead } = await handle.read(buf, pos, length - pos, pos);
      if (!bytesRead) return;
      pos += bytesRead;
    }
    const detected = detectMediaFromHeader(
      buf.subarray(0, HEADER_SNIFF_BYTES),
      path.extname(resolvedPath),
    );
    if (!detected) return;
    const summary = formatMediaSummary(detected.kind, detected.mimeType, size, oversized);
    if (oversized) return { status: "oversized", summary };
    if (!preview) return { status: "ready", version };

    if (fileVersion(await handle.stat({ bigint: true })) !== version) return;
    // Without a preflight version (e.g. extensionless PDF), require a lossless match.
    if (!buf.equals(Buffer.from(preview.text))) {
      if (!preview.version || !(await matchesReadPreview(buf, rawPath, cwd, preview.text))) return;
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
      summary,
    };
  } finally {
    await handle.close().catch(() => {});
  }
}
