import { readFile } from "node:fs/promises";
import { asRecord } from "../acp/shared.ts";

export const AGY_STATE_ENTRY_TYPE = "antigravity-state";

export interface AgyConversationState {
  version: 1;
  kind: "conversation";
  sessionId: string;
  conversationId: string;
  cwd: string;
  turns: number;
  lastMessageId?: string;
}

export interface AgyResetState {
  version: 1;
  kind: "reset";
  sessionId: string;
  cwd: string;
}

export type AgyPersistedState = AgyConversationState | AgyResetState;

export interface SessionEntryLike {
  type: string;
  id?: string;
  parentId?: string | null;
  customType?: string;
  data?: unknown;
  message?: { role?: string };
}

export interface AgyForkCandidate {
  parentSessionId: string;
  markerEntryId: string;
  conversationId: string;
  cwd: string;
  turns: number;
  lastMessageId?: string;
}

export interface AgyForkSource {
  conversationId: string;
  turns: number;
  messageId?: string;
}

export type AgyBranchResolution =
  | { status: "active"; state: AgyConversationState }
  | { status: "fork"; source: AgyForkSource }
  | { status: "reset" }
  | { status: "invalidated" }
  | { status: "none" };

/** Entries after a marker that do not alter what the agy conversation holds. */
const NON_CONTEXT_ENTRY_TYPES = new Set([
  "session",
  "custom",
  "label",
  "session_info",
  "thinking_level_change",
  "model_change",
  "usage",
]);

function isBoundedString(value: unknown, maxLen: number): value is string {
  return typeof value === "string" && value.length > 0 && value.length <= maxLen;
}

/** Narrow unknown custom entry data to a valid state record, ignoring foreign or corrupt shapes. */
export function parseAgyStateEntry(data: unknown): AgyPersistedState | undefined {
  const record = asRecord(data);
  if (!record) return undefined;
  if (record.version !== 1) return undefined;
  if (!isBoundedString(record.sessionId, 256) || !isBoundedString(record.cwd, 4096)) {
    return undefined;
  }

  if (record.kind === "reset") {
    return {
      version: 1,
      kind: "reset",
      sessionId: record.sessionId,
      cwd: record.cwd,
    };
  }
  if (record.kind !== "conversation") return undefined;
  if (!isBoundedString(record.conversationId, 256)) return undefined;
  if (!Number.isSafeInteger(record.turns) || (record.turns as number) < 0) return undefined;
  const lastMessageId = isBoundedString(record.lastMessageId, 256)
    ? record.lastMessageId
    : undefined;

  return {
    version: 1,
    kind: "conversation",
    sessionId: record.sessionId,
    conversationId: record.conversationId,
    cwd: record.cwd,
    turns: record.turns as number,
    ...(lastMessageId ? { lastMessageId } : {}),
  };
}

/**
 * Locate the unique `antigravity-state` entry written immediately after a
 * finalized assistant leaf (allowing only non-context entries in between).
 * Used when Pi `/tree` navigation or `/clone` lands on an assistant message
 * whose `agent_end` state marker sits as its direct child.
 */
type ChildrenIndex = ReadonlyMap<string, readonly SessionEntryLike[]>;

function buildChildrenIndex(entries: readonly SessionEntryLike[]): ChildrenIndex {
  const childrenByParent = new Map<string, SessionEntryLike[]>();
  for (const entry of entries) {
    if (typeof entry.parentId !== "string" || entry.parentId.length === 0) continue;
    let children = childrenByParent.get(entry.parentId);
    if (!children) {
      children = [];
      childrenByParent.set(entry.parentId, children);
    }
    children.push(entry);
  }
  return childrenByParent;
}

/** Lazily build the parent -> children index at most once per resolution pass. */
function lazyChildrenIndex(entries: readonly SessionEntryLike[]): () => ChildrenIndex {
  let index: ChildrenIndex | undefined;
  return () => {
    index ??= buildChildrenIndex(entries);
    return index;
  };
}

function findTrailingAgyStateForLeaf(
  leafId: string,
  childrenByParent: ChildrenIndex,
): { entry: SessionEntryLike; state: AgyPersistedState } | undefined {
  let matched: { entry: SessionEntryLike; state: AgyPersistedState } | undefined;
  const queue: string[] = [leafId];
  const visited = new Set<string>(queue);
  for (let i = 0; i < queue.length; i += 1) {
    const parentId = queue[i];
    const children = childrenByParent.get(parentId);
    if (!children) continue;
    for (const child of children) {
      if (child.type === "custom" && child.customType === AGY_STATE_ENTRY_TYPE) {
        const state = parseAgyStateEntry(child.data);
        if (!state) continue;
        if (state.kind === "reset") return undefined;
        if (matched) {
          const prev = matched.state;
          if (
            prev.kind !== "conversation" ||
            prev.sessionId !== state.sessionId ||
            prev.conversationId !== state.conversationId ||
            prev.turns !== state.turns ||
            prev.lastMessageId !== state.lastMessageId
          ) {
            return undefined;
          }
          continue;
        }
        matched = { entry: child, state };
        continue;
      }
      if (!NON_CONTEXT_ENTRY_TYPES.has(child.type)) continue;
      if (typeof child.id === "string" && child.id.length > 0 && !visited.has(child.id)) {
        visited.add(child.id);
        queue.push(child.id);
      }
    }
  }
  return matched;
}

function hasAdvancedConversationTurn(
  allEntries: readonly SessionEntryLike[],
  sessionId: string,
  conversationId: string,
  turns: number,
): boolean {
  for (const entry of allEntries) {
    if (entry.type !== "custom" || entry.customType !== AGY_STATE_ENTRY_TYPE) continue;
    const state = parseAgyStateEntry(entry.data);
    if (
      state?.kind === "conversation" &&
      state.sessionId === sessionId &&
      state.conversationId === conversationId &&
      state.turns > turns
    ) {
      return true;
    }
  }
  return false;
}

function evaluateStateMarker(
  state: AgyPersistedState,
  sessionId: string,
  cwd: string,
  allEntries?: readonly SessionEntryLike[],
): Exclude<AgyBranchResolution, { status: "none" }> {
  if (state.sessionId !== sessionId || state.cwd !== cwd) {
    return { status: "invalidated" };
  }
  if (state.kind === "reset") {
    return { status: "reset" };
  }
  if (
    allEntries &&
    hasAdvancedConversationTurn(allEntries, sessionId, state.conversationId, state.turns)
  ) {
    if (state.lastMessageId && state.turns > 0) {
      return {
        status: "fork",
        source: {
          conversationId: state.conversationId,
          turns: state.turns,
          messageId: state.lastMessageId,
        },
      };
    }
    return { status: "invalidated" };
  }
  return { status: "active", state };
}

/**
 * Resolve the ACP conversation state for the current Pi session branch.
 *
 * Forked sessions get a new `sessionId`, tree rewinds past an already-advanced
 * ACP turn return `fork` when `lastMessageId` is recorded (otherwise
 * `invalidated`), compactions/foreign entries invalidate, and `/agy-reset`
 * appends an explicit `reset` marker.
 */
export function resolveAgyBranchState(
  sessionId: string,
  cwd: string,
  branchEntries: readonly SessionEntryLike[],
  allEntries?: readonly SessionEntryLike[],
): AgyBranchResolution {
  const childrenIndex = allEntries ? lazyChildrenIndex(allEntries) : undefined;
  for (let i = branchEntries.length - 1; i >= 0; i -= 1) {
    const entry = branchEntries[i];
    if (entry.type === "custom" && entry.customType === AGY_STATE_ENTRY_TYPE) {
      const state = parseAgyStateEntry(entry.data);
      if (!state) continue;
      return evaluateStateMarker(state, sessionId, cwd, allEntries);
    }

    if (entry.type === "custom_message") continue;
    if (entry.type === "message") {
      const role = entry.message?.role;
      if (role === "custom" || role === "system" || role === "user" || role === "bashExecution") {
        continue;
      }
      if (role === "assistant" && childrenIndex && typeof entry.id === "string" && entry.id) {
        const trailing = findTrailingAgyStateForLeaf(entry.id, childrenIndex());
        if (trailing) {
          return evaluateStateMarker(trailing.state, sessionId, cwd, allEntries);
        }
      }
      return { status: "invalidated" };
    }
    if (!NON_CONTEXT_ENTRY_TYPES.has(entry.type)) {
      return { status: "invalidated" };
    }
  }
  return { status: "none" };
}

/**
 * Validate branch integrity for an active mid-turn continuation (bridged image
 * handoff or mid-turn steering). Because `antigravity-state` is only persisted at
 * `agent_end`, trailing `assistant` and `toolResult` messages from the live Pi
 * turn are expected and do not invalidate the in-flight ACP session.
 */
export function resolveInTurnBranchState(
  sessionId: string,
  cwd: string,
  branchEntries: readonly SessionEntryLike[],
  allEntries?: readonly SessionEntryLike[],
  activeConversationId?: string,
): "ok" | "reset" | "invalidated" {
  const childrenIndex = allEntries ? lazyChildrenIndex(allEntries) : undefined;
  const classify = (state: AgyPersistedState): "ok" | "reset" | "invalidated" => {
    const resolution = evaluateStateMarker(state, sessionId, cwd, allEntries);
    if (resolution.status === "active") return "ok";
    if (resolution.status === "fork") {
      // When the in-flight turn already forked into a fresh ACP session, the
      // historical marker's advanced turns belong to the parent conversation.
      return activeConversationId && activeConversationId !== resolution.source.conversationId
        ? "ok"
        : "invalidated";
    }
    return resolution.status;
  };

  for (let i = branchEntries.length - 1; i >= 0; i -= 1) {
    const entry = branchEntries[i];
    if (entry.type === "custom" && entry.customType === AGY_STATE_ENTRY_TYPE) {
      const state = parseAgyStateEntry(entry.data);
      if (!state) continue;
      return classify(state);
    }

    if (entry.type === "custom_message") continue;
    if (entry.type === "message") {
      if (
        entry.message?.role === "assistant" &&
        childrenIndex &&
        typeof entry.id === "string" &&
        entry.id
      ) {
        const trailing = findTrailingAgyStateForLeaf(entry.id, childrenIndex());
        if (trailing) {
          return classify(trailing.state);
        }
      }
      continue;
    }
    if (!NON_CONTEXT_ENTRY_TYPES.has(entry.type)) {
      return "invalidated";
    }
  }
  return "ok";
}

/**
 * Identify a fork candidate when a newly cloned/forked Pi session's branch ends
 * cleanly on a valid parent `antigravity-state` conversation marker (`turns > 0`,
 * same `cwd`) with no trailing context-mutating entries.
 */
export function findAgyForkCandidate(
  sessionId: string,
  cwd: string,
  branchEntries: readonly SessionEntryLike[],
): AgyForkCandidate | undefined {
  for (let i = branchEntries.length - 1; i >= 0; i -= 1) {
    const entry = branchEntries[i];
    if (entry.type === "custom" && entry.customType === AGY_STATE_ENTRY_TYPE) {
      const state = parseAgyStateEntry(entry.data);
      if (!state) continue;
      if (
        state.kind !== "conversation" ||
        state.turns <= 0 ||
        state.cwd !== cwd ||
        state.sessionId === sessionId ||
        typeof entry.id !== "string" ||
        entry.id.length === 0
      ) {
        return undefined;
      }
      return {
        parentSessionId: state.sessionId,
        markerEntryId: entry.id,
        conversationId: state.conversationId,
        cwd: state.cwd,
        turns: state.turns,
        ...(state.lastMessageId ? { lastMessageId: state.lastMessageId } : {}),
      };
    }

    if (!NON_CONTEXT_ENTRY_TYPES.has(entry.type)) {
      return undefined;
    }
  }
  return undefined;
}

/**
 * Verify that `candidate.markerEntryId` sits at the exact context tip of its
 * parent Pi session: no later turn markers for that conversation anywhere in the
 * parent file, and no descendant context-mutating or `antigravity-state` entries
 * beneath `markerEntryId`.
 */
export function verifyParentSessionForkable(
  parentHeaderId: string | undefined,
  parentEntries: readonly SessionEntryLike[],
  candidate: AgyForkCandidate,
): boolean {
  if (!parentHeaderId || parentHeaderId !== candidate.parentSessionId) {
    return false;
  }

  let foundMarker = false;
  const childrenByParent = new Map<string, SessionEntryLike[]>();

  for (const entry of parentEntries) {
    if (typeof entry.parentId === "string" && entry.parentId.length > 0) {
      let children = childrenByParent.get(entry.parentId);
      if (!children) {
        children = [];
        childrenByParent.set(entry.parentId, children);
      }
      children.push(entry);
    }

    if (entry.type === "custom" && entry.customType === AGY_STATE_ENTRY_TYPE) {
      const state = parseAgyStateEntry(entry.data);
      if (!state) continue;
      if (
        entry.id === candidate.markerEntryId &&
        state.kind === "conversation" &&
        state.sessionId === candidate.parentSessionId &&
        state.conversationId === candidate.conversationId &&
        state.cwd === candidate.cwd &&
        state.turns === candidate.turns
      ) {
        foundMarker = true;
      }
    }
  }

  if (
    !foundMarker ||
    hasAdvancedConversationTurn(
      parentEntries,
      candidate.parentSessionId,
      candidate.conversationId,
      candidate.turns,
    )
  ) {
    return false;
  }

  const queue: string[] = [candidate.markerEntryId];
  const visited = new Set<string>(queue);
  for (let i = 0; i < queue.length; i += 1) {
    const parentId = queue[i];
    const children = childrenByParent.get(parentId);
    if (!children) continue;
    for (const child of children) {
      if (child.type === "custom" && child.customType === AGY_STATE_ENTRY_TYPE) {
        if (parseAgyStateEntry(child.data)) {
          return false;
        }
      } else if (!NON_CONTEXT_ENTRY_TYPES.has(child.type)) {
        return false;
      }
      if (typeof child.id === "string" && child.id.length > 0 && !visited.has(child.id)) {
        visited.add(child.id);
        queue.push(child.id);
      }
    }
  }

  return true;
}

function findTrailingAssistantLeafId(
  branchEntries: readonly SessionEntryLike[],
): string | undefined {
  for (let i = branchEntries.length - 1; i >= 0; i -= 1) {
    const entry = branchEntries[i];
    if (entry.type === "message" && entry.message?.role === "assistant") {
      return typeof entry.id === "string" && entry.id.length > 0 ? entry.id : undefined;
    }
    if (!NON_CONTEXT_ENTRY_TYPES.has(entry.type)) {
      return undefined;
    }
  }
  return undefined;
}

/**
 * Resolve the forkable parent `agy` conversation for a newly cloned or forked
 * Pi session:
 * - When the branch ends on a parent `antigravity-state` carrying `lastMessageId`,
 *   per-turn ACP `session/fork` (`_meta.jetbrains.air.fork`) can branch directly
 *   after that turn even if the parent conversation later advanced.
 * - Otherwise, reads `previousSessionFile` to either resolve a direct trailing
 *   `antigravity-state` child of an assistant leaf (after `/tree` + `/clone`) or
 *   verify exact parent-tip soundness for legacy markers without `lastMessageId`.
 */
export async function resolveForkableParentAgyConversation(options: {
  sessionId: string;
  cwd: string;
  branchEntries: readonly SessionEntryLike[];
  previousSessionFile: string | undefined;
  signal?: AbortSignal;
}): Promise<AgyForkSource | undefined> {
  if (!options.previousSessionFile || options.signal?.aborted) {
    return undefined;
  }
  const directCandidate = findAgyForkCandidate(
    options.sessionId,
    options.cwd,
    options.branchEntries,
  );
  if (directCandidate?.lastMessageId) {
    return {
      conversationId: directCandidate.conversationId,
      turns: directCandidate.turns,
      messageId: directCandidate.lastMessageId,
    };
  }

  const trailingAssistantLeafId = directCandidate
    ? undefined
    : findTrailingAssistantLeafId(options.branchEntries);
  if (!directCandidate && !trailingAssistantLeafId) {
    return undefined;
  }

  let raw: string;
  try {
    raw = await readFile(options.previousSessionFile, {
      encoding: "utf8",
      signal: options.signal,
    });
  } catch {
    return undefined;
  }

  let parentHeaderId: string | undefined;
  const parentEntries: SessionEntryLike[] = [];

  for (const rawLine of raw.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch {
      return undefined;
    }
    const record = asRecord(parsed);
    if (!record || typeof record.type !== "string") continue;
    if (record.type === "session") {
      if (typeof record.id === "string" && record.id.length > 0) {
        parentHeaderId = record.id;
      }
      continue;
    }
    const customType = typeof record.customType === "string" ? record.customType : undefined;
    const isAgyState = record.type === "custom" && customType === AGY_STATE_ENTRY_TYPE;
    parentEntries.push({
      type: record.type,
      ...(typeof record.id === "string" ? { id: record.id } : {}),
      ...(typeof record.parentId === "string" || record.parentId === null
        ? { parentId: record.parentId }
        : {}),
      ...(customType !== undefined ? { customType } : {}),
      ...(isAgyState ? { data: record.data } : {}),
    });
  }

  let candidate = directCandidate;
  if (!candidate && trailingAssistantLeafId) {
    const trailing = findTrailingAgyStateForLeaf(
      trailingAssistantLeafId,
      buildChildrenIndex(parentEntries),
    );
    if (
      trailing?.state.kind !== "conversation" ||
      trailing.state.turns <= 0 ||
      trailing.state.cwd !== options.cwd ||
      trailing.state.sessionId === options.sessionId ||
      typeof trailing.entry.id !== "string" ||
      trailing.entry.id.length === 0
    ) {
      return undefined;
    }
    candidate = {
      parentSessionId: trailing.state.sessionId,
      markerEntryId: trailing.entry.id,
      conversationId: trailing.state.conversationId,
      cwd: trailing.state.cwd,
      turns: trailing.state.turns,
      ...(trailing.state.lastMessageId ? { lastMessageId: trailing.state.lastMessageId } : {}),
    };
    if (candidate.lastMessageId && parentHeaderId === candidate.parentSessionId) {
      return {
        conversationId: candidate.conversationId,
        turns: candidate.turns,
        messageId: candidate.lastMessageId,
      };
    }
  }

  if (!candidate) return undefined;
  return verifyParentSessionForkable(parentHeaderId, parentEntries, candidate)
    ? { conversationId: candidate.conversationId, turns: candidate.turns }
    : undefined;
}
