import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import {
  decodedBase64ByteLength,
  detectMediaFromHeader,
  isCandidateMediaRead,
  loadReadToolMedia,
  probeOversizedReadMedia,
} from "../src/provider/media.ts";

test("isCandidateMediaRead gates non-media files while accepting media extensions and PDF magic text", () => {
  assert.equal(isCandidateMediaRead("src/index.ts"), false);
  assert.equal(isCandidateMediaRead("package.json", "{}"), false);
  assert.equal(isCandidateMediaRead("README.md", "# Title"), false);
  assert.equal(isCandidateMediaRead("docs/spec.pdf"), true);
  assert.equal(isCandidateMediaRead("@audio/clip.WAV"), true);
  assert.equal(isCandidateMediaRead("clip.mp4"), true);
  assert.equal(isCandidateMediaRead("recording.m4a"), true);
  assert.equal(isCandidateMediaRead("artifact-no-ext", "%PDF-1.7\n..."), true);
  assert.equal(isCandidateMediaRead("notes.ts", "const magic = '%PDF-1.4';"), false);
});

test("detectMediaFromHeader accurately sniffs magic bytes and rejects misleading text or ISO images", () => {
  assert.deepEqual(detectMediaFromHeader(Buffer.from("%PDF-1.7\n"), ".pdf"), {
    mimeType: "application/pdf",
    kind: "pdf",
  });
  assert.equal(detectMediaFromHeader(Buffer.from("// comment %PDF-1.7\n"), ".pdf"), undefined);
  assert.equal(detectMediaFromHeader(Buffer.from("plain text inside pdf"), ".pdf"), undefined);

  assert.deepEqual(detectMediaFromHeader(Buffer.from("RIFF\x24\x00\x00\x00WAVEfmt "), ".wav"), {
    mimeType: "audio/wav",
    kind: "audio",
  });
  assert.deepEqual(detectMediaFromHeader(Buffer.from("RIFF\x24\x00\x00\x00AVI LIST"), ".avi"), {
    mimeType: "video/x-msvideo",
    kind: "video",
  });
  assert.deepEqual(detectMediaFromHeader(Buffer.from("FORM\x00\x00\x00\x10AIFF"), ".aiff"), {
    mimeType: "audio/aiff",
    kind: "audio",
  });
  assert.deepEqual(detectMediaFromHeader(Buffer.from("fLaC\x00\x00\x00\x22"), ".flac"), {
    mimeType: "audio/flac",
    kind: "audio",
  });
  assert.deepEqual(detectMediaFromHeader(Buffer.from("OggS\x00\x02"), ".ogg"), {
    mimeType: "audio/ogg",
    kind: "audio",
  });
  assert.deepEqual(detectMediaFromHeader(Buffer.from("OggS\x00\x02"), ".ogv"), {
    mimeType: "video/ogg",
    kind: "video",
  });

  // ISO BMFF (`ftyp`): video, audio, and rejected image brands (AVIF/HEIC).
  assert.deepEqual(
    detectMediaFromHeader(Buffer.from("\x00\x00\x00\x18ftypisom\x00\x00\x00\x00"), ".mp4"),
    { mimeType: "video/mp4", kind: "video" },
  );
  assert.deepEqual(
    detectMediaFromHeader(Buffer.from("\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00"), ".m4a"),
    { mimeType: "audio/mp4", kind: "audio" },
  );
  assert.deepEqual(
    detectMediaFromHeader(Buffer.from("\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00"), ".mov"),
    { mimeType: "video/quicktime", kind: "video" },
  );
  assert.deepEqual(
    detectMediaFromHeader(Buffer.from("\x00\x00\x00\x18ftyp3gp5\x00\x00\x00\x00"), ".3gp"),
    { mimeType: "video/3gpp", kind: "video" },
  );
  assert.equal(
    detectMediaFromHeader(Buffer.from("\x00\x00\x00\x18ftypavif\x00\x00\x00\x00"), ".mp4"),
    undefined,
  );
  assert.equal(
    detectMediaFromHeader(Buffer.from("\x00\x00\x00\x18ftypheic\x00\x00\x00\x00"), ".mp4"),
    undefined,
  );

  // EBML WebM vs Matroska.
  const webmHeader = Buffer.concat([
    Buffer.from([0x1a, 0x45, 0xdf, 0xa3, 0x9f, 0x42, 0x82, 0x84]),
    Buffer.from("webm"),
  ]);
  assert.deepEqual(detectMediaFromHeader(webmHeader, ".webm"), {
    mimeType: "video/webm",
    kind: "video",
  });
  assert.deepEqual(detectMediaFromHeader(webmHeader, ".weba"), {
    mimeType: "audio/webm",
    kind: "audio",
  });
  const mkvHeader = Buffer.concat([
    Buffer.from([0x1a, 0x45, 0xdf, 0xa3, 0x9f, 0x42, 0x82, 0x88]),
    Buffer.from("matroska"),
  ]);
  assert.deepEqual(detectMediaFromHeader(mkvHeader, ".mkv"), {
    mimeType: "video/x-matroska",
    kind: "video",
  });

  // MPEG video, ID3 MP3, raw MP3 sync, ADTS AAC.
  assert.deepEqual(detectMediaFromHeader(Buffer.from([0x00, 0x00, 0x01, 0xba]), ".mpg"), {
    mimeType: "video/mpeg",
    kind: "video",
  });
  assert.deepEqual(detectMediaFromHeader(Buffer.from("ID3\x04\x00"), ".mp3"), {
    mimeType: "audio/mpeg",
    kind: "audio",
  });
  assert.deepEqual(detectMediaFromHeader(Buffer.from([0xff, 0xfb, 0x90, 0x64]), ".mp3"), {
    mimeType: "audio/mpeg",
    kind: "audio",
  });
  assert.deepEqual(detectMediaFromHeader(Buffer.from([0xff, 0xf1, 0x50, 0x80]), ".aac"), {
    mimeType: "audio/aac",
    kind: "audio",
  });
});

test("decodedBase64ByteLength computes exact byte count across padding forms", () => {
  assert.equal(decodedBase64ByteLength(""), 0);
  assert.equal(decodedBase64ByteLength(Buffer.from("a").toString("base64")), 1);
  assert.equal(decodedBase64ByteLength(Buffer.from("ab").toString("base64")), 2);
  assert.equal(decodedBase64ByteLength(Buffer.from("abc").toString("base64")), 3);
});

test("loadReadToolMedia loads verified PDF/audio/video files and handles plain-text, empty, missing, and oversized cases", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-media-"));
  try {
    const pdfBytes = Buffer.from("%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n");
    const pdfPath = path.join(tmpDir, "spec.pdf");
    fs.writeFileSync(pdfPath, pdfBytes);

    const loadedPdf = await loadReadToolMedia("@spec.pdf", tmpDir);
    assert.equal(loadedPdf?.status, "ok");
    if (loadedPdf?.status === "ok") {
      assert.equal(loadedPdf.item.kind, "pdf");
      assert.equal(loadedPdf.item.mimeType, "application/pdf");
      assert.equal(loadedPdf.item.byteLength, pdfBytes.byteLength);
      assert.match(loadedPdf.summary, /^Read PDF file \[application\/pdf\] \(/);
      assert.deepEqual(loadedPdf.item.block, {
        type: "resource",
        resource: {
          uri: pathToFileURL(pdfPath).href,
          mimeType: "application/pdf",
          blob: pdfBytes.toString("base64"),
        },
      });
    }

    const wavBytes = Buffer.from("RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00data");
    fs.writeFileSync(path.join(tmpDir, "beep.wav"), wavBytes);
    const loadedWav = await loadReadToolMedia("beep.wav", tmpDir);
    assert.equal(loadedWav?.status, "ok");
    if (loadedWav?.status === "ok") {
      assert.equal(loadedWav.item.kind, "audio");
      assert.deepEqual(loadedWav.item.block, {
        type: "audio",
        data: wavBytes.toString("base64"),
        mimeType: "audio/wav",
      });
      assert.match(loadedWav.summary, /^Read audio file \[audio\/wav\] \(/);
    }

    const mp4Bytes = Buffer.from("\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom");
    const mp4Path = path.join(tmpDir, "clip.mp4");
    fs.writeFileSync(mp4Path, mp4Bytes);
    const loadedMp4 = await loadReadToolMedia(mp4Path, tmpDir);
    assert.equal(loadedMp4?.status, "ok");
    if (loadedMp4?.status === "ok") {
      assert.equal(loadedMp4.item.kind, "video");
      assert.deepEqual(loadedMp4.item.block, {
        type: "resource",
        resource: {
          uri: pathToFileURL(mp4Path).href,
          mimeType: "video/mp4",
          blob: mp4Bytes.toString("base64"),
        },
      });
      assert.match(loadedMp4.summary, /^Read video file \[video\/mp4\] \(/);
    }

    // Extensionless PDF discovered via Pi's read text snippet.
    const noExtPath = path.join(tmpDir, "blobfile");
    fs.writeFileSync(noExtPath, pdfBytes);
    const loadedNoExt = await loadReadToolMedia(noExtPath, tmpDir, {
      firstText: "%PDF-1.4\n...",
    });
    assert.equal(loadedNoExt?.status, "ok");

    // Plain-text file with `.pdf` extension is NOT hijacked.
    fs.writeFileSync(path.join(tmpDir, "fake.pdf"), "PLAIN_TEXT_NOT_A_PDF\n");
    assert.equal(await loadReadToolMedia("fake.pdf", tmpDir), undefined);

    // Empty / missing / non-media text files return undefined.
    fs.writeFileSync(path.join(tmpDir, "empty.pdf"), "");
    assert.equal(await loadReadToolMedia("empty.pdf", tmpDir), undefined);
    assert.equal(await loadReadToolMedia("missing.pdf", tmpDir), undefined);
    assert.equal(await loadReadToolMedia("README.md", tmpDir), undefined);

    // Oversized media returns a clean notice without loading the payload into memory.
    const bigPdf = Buffer.concat([Buffer.from("%PDF-1.4\n"), Buffer.alloc(200, 0x41)]);
    fs.writeFileSync(path.join(tmpDir, "big.pdf"), bigPdf);
    const oversized = await loadReadToolMedia("big.pdf", tmpDir, { maxItemBytes: 100 });
    assert.equal(oversized?.status, "oversized");
    if (oversized?.status === "oversized") {
      assert.equal(oversized.mimeType, "application/pdf");
      assert.equal(oversized.byteLength, bigPdf.byteLength);
      assert.match(oversized.summary, /exceeds Antigravity ACP 20 MB per-file inline media limit/);
    }

    // probeOversizedReadMedia pre-flight blocks oversized verified media while skipping small/text/fake files.
    assert.match(
      (await probeOversizedReadMedia("big.pdf", tmpDir, { maxItemBytes: 100 })) ?? "",
      /exceeds Antigravity ACP 20 MB per-file inline media limit/,
    );
    assert.equal(
      await probeOversizedReadMedia("spec.pdf", tmpDir, { maxItemBytes: 100 }),
      undefined,
    );
    assert.equal(
      await probeOversizedReadMedia("fake.pdf", tmpDir, { maxItemBytes: 10 }),
      undefined,
    );
    assert.equal(
      await probeOversizedReadMedia("README.md", tmpDir, { maxItemBytes: 10 }),
      undefined,
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
