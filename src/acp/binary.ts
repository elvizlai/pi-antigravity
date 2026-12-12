import type { spawn } from "node:child_process";
import { promises as fs, statSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { stripVTControlCharacters } from "node:util";
import { gte, valid } from "semver";
import which from "which";
import { execAgyCommand } from "./process-tree.ts";
import { makeAbortError } from "./shared.ts";

/** Minimum `agy` CLI version required. */
const MIN_AGY_VERSION = "1.5.28";

const AGY_INSTALL_HINT =
  "Install or upgrade Antigravity CLI >= 1.5.28 (`agy update`, `npm i -g @google/antigravity`, or official installer) and ensure `agy` is on PATH.";

const AGY_PROBE_TIMEOUT_MS = 10_000;

function isRegularFileSync(filePath: string): boolean {
  try {
    return statSync(filePath).isFile();
  } catch {
    return false;
  }
}

function candidateAgyPaths(home = os.homedir()): string[] {
  const candidates =
    process.platform === "win32"
      ? [path.join(home, ".local", "bin", "agy.exe"), path.join(home, ".local", "bin", "agy.cmd")]
      : ["/opt/homebrew/bin/agy", "/usr/local/bin/agy", path.join(home, ".local", "bin", "agy")];
  return candidates;
}

/** Locate the `agy` CLI binary across PATH and standard installation directories. */
export function getAgyBinary(overridePath?: string): string {
  const custom = overridePath ?? process.env.PI_ANTIGRAVITY_BINARY;
  if (custom) {
    if (isRegularFileSync(custom)) return custom;
    throw new AgyCompatibilityError(
      `Configured Antigravity binary not found at "${custom}". ${AGY_INSTALL_HINT}`,
    );
  }

  const fromPath = which.sync("agy", { nothrow: true });
  if (fromPath && isRegularFileSync(fromPath)) return fromPath;

  for (const candidate of candidateAgyPaths()) {
    if (isRegularFileSync(candidate)) return candidate;
  }

  throw new AgyCompatibilityError(`Antigravity CLI ("agy") not found. ${AGY_INSTALL_HINT}`);
}

export function parseAgyVersion(output: string): string | undefined {
  const cleaned = output.trim();
  if (!cleaned) return undefined;
  const tokens = cleaned.split(/\s+/);
  for (const token of tokens) {
    const normalized = valid(token.replace(/^v/i, ""));
    if (normalized) return normalized;
  }
  const match = /\bv?(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)/.exec(cleaned);
  return match ? (valid(match[1]) ?? undefined) : undefined;
}

export class AgyCompatibilityError extends Error {
  readonly detectedVersion?: string;
  readonly minimumVersion = MIN_AGY_VERSION;
  readonly binaryPath?: string;

  constructor(message: string, options?: { detectedVersion?: string; binaryPath?: string }) {
    super(message);
    this.name = "AgyCompatibilityError";
    this.detectedVersion = options?.detectedVersion;
    this.binaryPath = options?.binaryPath;
  }
}

export interface AgyBinaryInfo {
  binary: string;
  version: string;
}

const versionChecks = new Map<string, { fingerprint: string; result: Promise<AgyBinaryInfo> }>();

export function resetAgyBinaryCache(): void {
  versionChecks.clear();
}

async function defaultVersionRunner(binary: string): Promise<string> {
  const res = await execAgyCommand(binary, ["--version"], {
    timeoutMs: AGY_PROBE_TIMEOUT_MS,
    abortMessage: "Antigravity version probe aborted.",
    timeoutMessage: `Timed out waiting for \`${binary} --version\` after ${AGY_PROBE_TIMEOUT_MS}ms.`,
  });
  if (res.code !== 0) {
    throw new Error(
      res.stderr.trim() || res.stdout.trim() || `\`agy --version\` exited ${res.code}.`,
    );
  }
  return `${res.stdout}\n${res.stderr}`.trim();
}

async function binaryFingerprint(binary: string): Promise<string> {
  try {
    const st = await fs.stat(binary);
    return `${st.ino}:${st.size}:${st.mtimeMs}:${st.ctimeMs}`;
  } catch {
    return "unknown";
  }
}

/** Verify that `agy` exists and meets `MIN_AGY_VERSION`. Cached per binary file stats. */
export async function checkAgyBinary(options?: {
  binaryPath?: string;
  signal?: AbortSignal;
  runner?: typeof defaultVersionRunner;
}): Promise<AgyBinaryInfo> {
  const { signal, runner = defaultVersionRunner } = options ?? {};
  const aborted = () => makeAbortError("Antigravity version probe aborted.");
  if (signal?.aborted) throw aborted();
  const binary = getAgyBinary(options?.binaryPath);
  const fingerprint = await binaryFingerprint(binary);
  if (signal?.aborted) throw aborted();

  async function probe(): Promise<AgyBinaryInfo> {
    const output = await runner(binary);
    const version = parseAgyVersion(output);
    if (!version) {
      throw new AgyCompatibilityError(
        `Could not determine Antigravity CLI version from \`${binary} --version\` output: ${JSON.stringify(output)}. ${AGY_INSTALL_HINT}`,
        { binaryPath: binary },
      );
    }
    if (!gte(version, MIN_AGY_VERSION)) {
      throw new AgyCompatibilityError(
        `Antigravity CLI v${version} is too old for \`agy acp\`. Upgrade to >= v${MIN_AGY_VERSION}. ${AGY_INSTALL_HINT}`,
        { detectedVersion: version, binaryPath: binary },
      );
    }

    return { binary, version };
  }

  // Share both pending and successful probes, never a failure or a caller's cancellation.
  let check = versionChecks.get(binary);
  if (check?.fingerprint !== fingerprint) {
    const result = probe().catch((error) => {
      if (versionChecks.get(binary)?.result === result) versionChecks.delete(binary);
      throw error;
    });
    check = { fingerprint, result };
    versionChecks.set(binary, check);
  }

  const { result } = check;
  if (!signal) return result;
  return new Promise<AgyBinaryInfo>((resolve, reject) => {
    const onAbort = () => reject(aborted());
    signal.addEventListener("abort", onAbort, { once: true });
    result.then(resolve, reject).finally(() => signal.removeEventListener("abort", onAbort));
  });
}

export interface AgyAuthStatus {
  signedIn: boolean;
  summary: string;
}

/** Check `agy login --status` (added in agy 1.5.28) without starting an ACP session. */
export async function checkAgyAuthStatus(options?: {
  binary?: string;
  binaryPath?: string;
  signal?: AbortSignal;
  timeoutMs?: number;
  spawnProcess?: typeof spawn;
}): Promise<AgyAuthStatus> {
  const binary = options?.binary ?? getAgyBinary(options?.binaryPath);
  const timeoutMs = options?.timeoutMs ?? AGY_PROBE_TIMEOUT_MS;
  const res = await execAgyCommand(binary, ["login", "--status"], {
    signal: options?.signal,
    timeoutMs,
    spawnProcess: options?.spawnProcess,
    abortMessage: "Antigravity auth status check aborted.",
    timeoutMessage: `Timed out waiting for \`${binary} login --status\` after ${timeoutMs}ms.`,
  });
  const firstLine = stripVTControlCharacters(`${res.stdout}\n${res.stderr}`)
    .replace(/\r/g, "\n")
    .split("\n")
    .map((line) => line.trim())
    .find(Boolean);

  if (res.code === 0) {
    return { signedIn: true, summary: firstLine || "Signed in" };
  }
  if (!firstLine) {
    return { signedIn: false, summary: "Not signed in (run `agy login`)" };
  }
  return {
    signedIn: false,
    summary: /\bagy login\b/i.test(firstLine) ? firstLine : `${firstLine} (run \`agy login\`)`,
  };
}
