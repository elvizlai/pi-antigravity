/**
 * Upstream banner error & quota-exhaustion detection for `agy acp`.
 *
 * When personal quota is exhausted or an upstream API/RPC call fails cleanly
 * after prior steps, `agy acp` emits a standalone `⚠ ...` `agent_message_chunk`
 * and resolves `session/prompt` with `stopReason: "end_turn"` instead of a
 * JSON-RPC error, with no final-step `agent_thought_chunk` and no trailing
 * `usage_update`.
 */

export interface AgyTurnBanner {
  kind: "quota" | "api_error";
  message: string;
}

const MAX_QUOTA_BANNER_LENGTH = 1_200;
const MAX_API_ERROR_BANNER_LENGTH = 1_500;
const MAX_BANNER_NON_EMPTY_LINES = 5;

const QUOTA_CORE_REGEX =
  /(?:Individual quota reached|quota(?:\s+limit)?\s+reached|(?:5-hour(?:\s+third-party)?\s+)?usage\s+limit\s+reached|You have exhausted your (?:capacity|quota)|prepaid balance is insufficient|AI credits balance is too low|\bNON_RETRYABLE_QUOTA_EXCEEDED\b|\bquota[_\s]+exceeded\b)/i;
const API_ERROR_BANNER_REGEX =
  /^(?:[A-Z][A-Z0-9_]{2,}(?:\s*\(code\s*\d+\))?:\s+\S+|(?:API|RPC|Authentication|Network|Internal)\s+error\b.*|Error(?:\s*\(code\s*\d+\))?:\s+\S+|(?:agent executor error|failed to construct executor):\s+\S+)/;
const AGY_USER_ERROR_BANNER_REGEX =
  /^(?:Verification Required\b|Verify your account\b|Your account (?:is blocked|is not eligible|is still under provisioning|has been (?:suspended|disabled|locked))\b|This (?:Google )?[Aa]ccount (?:doesn't have access|is not eligible)\b|Authentication expired\. Please log back in\b|Our servers are experiencing high traffic right now\b|There was a network issue connecting to the server\b|The requested model was not found, or your project does not have access to it\b|Agent execution terminated due to error\b)/;
const ACTION_LINK_SUFFIX_REGEX = /\r?\n\r?\n(?:[^\r\n]{1,120}:\s+)?https?:\/\/\S+$/;

// These quota messages can arrive without ⚠. Accept incomplete prefixes only
// while streaming; the final verdict still requires a complete quota error.
const BARE_QUOTA_STARTS = [
  "individual quota reached",
  "5-hour usage limit reached",
  "5-hour third-party usage limit reached",
  "your organization's prepaid balance",
  "your ai credits balance",
  "non_retryable_quota_exceeded",
];

function hasQuotaStart(text: string, partial: boolean): boolean {
  const firstLine = text.split("\n", 1)[0].toLowerCase();
  if (partial && "error:".startsWith(firstLine)) return true;
  const start = firstLine.replace(/^error:\s*/, "").replace(/\s+/g, " ");
  return BARE_QUOTA_STARTS.some(
    (prefix) =>
      (partial && prefix.startsWith(start)) ||
      (start.startsWith(prefix) && !/\w/.test(start.charAt(prefix.length))),
  );
}

/** Bound how much warning text the stream can hold while waiting for a final verdict. */
export function mayBeAgyErrorBanner(text: string): boolean {
  if (text.length > MAX_API_ERROR_BANNER_LENGTH) return false;
  const start = text.trimStart();
  return !start || start.startsWith("⚠") || hasQuotaStart(start, true);
}

/** Detect either a quota banner or a standalone upstream `⚠ <ERROR>: ...` banner. */
export function parseAgyErrorBanner(text: string): AgyTurnBanner | undefined {
  const trimmed = text.trim();
  if (!trimmed || trimmed.length > MAX_API_ERROR_BANNER_LENGTH) return undefined;
  if (trimmed.split("\n").filter((line) => line.trim()).length > MAX_BANNER_NON_EMPTY_LINES) {
    return undefined;
  }

  const warning = trimmed.startsWith("⚠");
  const message = trimmed.replace(/^⚠\s*/, "");
  if (
    trimmed.length <= MAX_QUOTA_BANNER_LENGTH &&
    (warning || hasQuotaStart(trimmed, false)) &&
    QUOTA_CORE_REGEX.test(message)
  ) {
    return { kind: "quota", message };
  }
  if (
    warning &&
    (API_ERROR_BANNER_REGEX.test(message) ||
      AGY_USER_ERROR_BANNER_REGEX.test(message) ||
      ACTION_LINK_SUFFIX_REGEX.test(message))
  ) {
    return { kind: "api_error", message };
  }
  return undefined;
}

/** Match RPC/process error messages caused by quota/capacity exhaustion. */
export function isAgyQuotaError(message: string): boolean {
  return QUOTA_CORE_REGEX.test(message) || /\bquota\s+exhausted\b/i.test(message);
}

const TRANSIENT_NOT_FOUND_BANNER_REGEX =
  /^NOT_FOUND\s*\(code\s*404\):\s*Requested entity was not found\.?$/i;

/**
 * Match the transient Google Cloud Code Assist `NOT_FOUND (code 404)` backend
 * routing error so established conversations can route it to Pi's auto-retry.
 */
export function isTransientAgyNotFoundError(message: string): boolean {
  return TRANSIENT_NOT_FOUND_BANNER_REGEX.test(message.trim());
}

const STALE_MODEL_CATALOG_ERROR_REGEX = /\bunknown model key\s+MODEL_PLACEHOLDER_[A-Z0-9_]+\b/i;

/**
 * Match `agy` worker failures caused by an internal `MODEL_PLACEHOLDER_*` enum
 * disappearing from the worker's in-memory model catalog after a bad background
 * `fetchAvailableModels` refresh. Disposing the worker and retrying on a fresh
 * process recovers the catalog cleanly.
 */
export function isStaleAgyModelCatalogError(message: string): boolean {
  return STALE_MODEL_CATALOG_ERROR_REGEX.test(message);
}

const TRANSIENT_USER_BANNER_REGEX =
  /^(?:Our servers are experiencing high traffic right now|There was a network issue connecting to the server)\b/i;
const AUTH_EXPIRED_BANNER_REGEX = /^Authentication expired\. Please log back in\b/i;
const MODEL_UNAVAILABLE_BANNER_REGEX =
  /^The requested model was not found, or your project does not have access to it\b/i;
const EXECUTOR_TERMINATED_BANNER_REGEX = /^Agent execution terminated due to error\.?$/i;

/**
 * Format the message Pi actually uses to decide autoRetry. Auth and model
 * failures should give actionable guidance without inviting a retry.
 */
export function formatAgyApiError(message: string): string {
  if (TRANSIENT_USER_BANNER_REGEX.test(message)) {
    return `Upstream provider returned an error: ${message}`;
  }
  if (AUTH_EXPIRED_BANNER_REGEX.test(message)) {
    return `${message} Run \`agy login\` to sign in again.`;
  }
  if (MODEL_UNAVAILABLE_BANNER_REGEX.test(message)) {
    return `${message} Run /agy-models to refresh available models or pick another model with /model.`;
  }
  if (EXECUTOR_TERMINATED_BANNER_REGEX.test(message)) {
    return "Antigravity agent execution stopped due to an error.";
  }
  return message;
}

/**
 * Per-turn signal tracker that guards against false positives if the model
 * quotes a short warning banner alongside real reasoning or usage updates.
 */
export class AgyQuotaTurnTracker {
  #hasToolActivity = false;
  #candidate: string | undefined = "";

  get hasToolActivity(): boolean {
    return this.#hasToolActivity;
  }

  noteText(text: string): void {
    if (this.#candidate === undefined) return;
    const next = this.#candidate + text;
    this.#candidate = next.length <= MAX_API_ERROR_BANNER_LENGTH ? next : undefined;
  }

  /** Reasoning or a positive usage update means this step is genuine output. */
  ruleOutBanner(): void {
    this.#candidate = undefined;
  }

  noteToolActivity(): void {
    this.#hasToolActivity = true;
    this.#candidate = "";
  }

  detectTurnErrorBanner(promptUsage?: {
    totalTokens?: number;
    outputTokens?: number;
  }): AgyTurnBanner | undefined {
    // Cumulative prompt usage can come entirely from previous tool steps.
    if (
      !this.#hasToolActivity &&
      ((promptUsage?.totalTokens ?? 0) > 0 || (promptUsage?.outputTokens ?? 0) > 0)
    ) {
      return undefined;
    }
    return this.#candidate ? parseAgyErrorBanner(this.#candidate) : undefined;
  }
}
