import assert from "node:assert/strict";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  type ExtensionCommandContext,
  initTheme,
  type Theme,
} from "@earendil-works/pi-coding-agent";
import {
  AgyWorkingStatusTracker,
  formatAgyCall,
  formatAgyDoctorReport,
  isStaleExtensionContextError,
  openAgyUsagePicker,
  summarizeAgyResult,
} from "../src/provider/render.ts";

const mockTheme = {
  fg: (role: string, text: string) => (role === "error" ? `ERR:${text}` : text),
  bold: (text: string) => text,
} as unknown as Theme;

test("formatAgyCall renders standard ACP kind, title, locations, and opaque rawInput cleanly", () => {
  const homeFile = path.join(os.homedir(), "work", "app.ts");
  assert.equal(
    formatAgyCall(
      {
        tool: "Read configuration",
        kind: "read",
        locations: [{ path: homeFile, line: 42 }],
      },
      mockTheme,
    ),
    "read Read configuration ~/work/app.ts:42",
  );

  // Skip locations already present in title and suppress redundant generic args when locations exist.
  assert.equal(
    formatAgyCall(
      {
        tool: `Edit ${homeFile}`,
        kind: "edit",
        locations: [{ path: homeFile }],
        input: { path: homeFile },
      },
      mockTheme,
    ),
    `edit Edit ${homeFile}`,
  );

  // When title equals standard kind, do not repeat the label.
  assert.equal(
    formatAgyCall(
      {
        tool: "execute",
        kind: "execute",
        input: { cmd: "npm test", cwd: "/tmp/repo" },
      },
      mockTheme,
    ),
    'execute cmd "npm test", cwd "/tmp/repo"',
  );

  // Arbitrary unknown/opaque inputs never emit invalid-arg errors.
  const other = formatAgyCall(
    {
      tool: "Parallel\n  Review",
      kind: "other",
      input: {
        role: "Auditor",
        count: 2,
        nested: { deep: true },
        items: ["a", "b"],
      },
    },
    mockTheme,
  );
  assert.doesNotMatch(other, /ERR:/);
  assert.equal(other, 'Parallel Review role "Auditor", count 2, nested {…} …');

  // Search and edit results summarize counts without inspecting internal tool names.
  assert.deepEqual(summarizeAgyResult("search", "a.ts:1:foo\nb.ts:2:bar"), { counts: "2 lines" });
  assert.deepEqual(summarizeAgyResult("edit", "diff: a.ts -1 lines +2 lines"), {
    counts: "-1/+2 lines",
  });
  assert.deepEqual(summarizeAgyResult("edit", "diff: a.ts +1 lines"), { counts: "+1 line" });
  assert.deepEqual(
    summarizeAgyResult(
      "edit",
      "diff: a.ts -1 lines +2 lines\ndiff: a.ts -2 lines +1 lines\ndiff: a.ts +3 lines",
    ),
    { counts: "3 edits (-3/+6 lines)" },
  );
  assert.deepEqual(summarizeAgyResult("edit", "diff: a.ts\ndiff: b.ts"), { counts: "2 edits" });
  assert.deepEqual(summarizeAgyResult("edit", "Edited file successfully"), {});
  assert.deepEqual(summarizeAgyResult("read", "a.ts\nb.ts"), {});
});

test("AgyWorkingStatusTracker tracks in-flight standard ACP titles until completion or error", () => {
  const tracker = new AgyWorkingStatusTracker();

  assert.equal(
    tracker.onActivity({
      type: "tool_start",
      callId: "c1",
      title: "Run\n  npm test",
      kind: "execute",
    }),
    "Run npm test…",
  );

  assert.equal(
    tracker.onActivity({
      type: "tool_update",
      callId: "c2",
      title: "Inspect src/index.ts",
      kind: "read",
    }),
    "Inspect src/index.ts…",
  );

  assert.equal(
    tracker.onActivity({
      type: "tool_error",
      callId: "c2",
      title: "Inspect src/index.ts",
      message: "failed",
    }),
    "Run npm test…",
  );

  assert.equal(
    tracker.onActivity({
      type: "tool_done",
      callId: "c1",
      title: "Run npm test",
    }),
    undefined,
  );
});

const STALE_CTX_ERROR_MSG =
  "This extension ctx is stale after session replacement or reload. Do not use a captured pi or command ctx after ctx.newSession(), ctx.fork(), ctx.switchSession(), or ctx.reload().";

test("isStaleExtensionContextError identifies Pi stale context errors", () => {
  assert.equal(isStaleExtensionContextError(new Error(STALE_CTX_ERROR_MSG)), true);
  assert.equal(isStaleExtensionContextError(new Error("something else")), false);
  assert.equal(isStaleExtensionContextError(STALE_CTX_ERROR_MSG), false);
});

test("openAgyUsagePicker exits cleanly on stale ctx or aborted parentSignal", async () => {
  const notifications: Array<{ msg: string; level?: string }> = [];
  const sampleReport = {
    groups: [
      {
        name: "Gemini",
        buckets: [{ id: "5h", name: "5h", window: "5h", remainingFraction: 0.9 }],
      },
    ],
  };

  // 1. Pre-aborted parentSignal returns without touching ctx getters.
  const preAborted = new AbortController();
  preAborted.abort();
  await openAgyUsagePicker(
    {
      get hasUI(): boolean {
        throw new Error(STALE_CTX_ERROR_MSG);
      },
    } as unknown as ExtensionCommandContext,
    async () => sampleReport,
    preAborted.signal,
  );

  // 2. hasUI: false path aborts cleanly when parentSignal aborts mid-fetch or ctx goes stale.
  const noUiAbort = new AbortController();
  let stale = false;
  await openAgyUsagePicker(
    {
      hasUI: false,
      ui: {
        notify: (msg: string, level?: string) => {
          if (stale) throw new Error(STALE_CTX_ERROR_MSG);
          notifications.push({ msg, level });
        },
      },
    } as unknown as ExtensionCommandContext,
    async (signal) => {
      assert.equal(signal?.aborted, false);
      stale = true;
      noUiAbort.abort();
      return sampleReport;
    },
    noUiAbort.signal,
  );
  assert.equal(notifications.length, 0);

  // Stale ctx error during !hasUI notify without parentSignal abort is also swallowed.
  await openAgyUsagePicker(
    {
      hasUI: false,
      ui: {
        notify: () => {
          throw new Error(STALE_CTX_ERROR_MSG);
        },
      },
    } as unknown as ExtensionCommandContext,
    async () => sampleReport,
  );

  // 3. hasUI: true path closes overlay cleanly on parentSignal abort without calling select/notify.
  initTheme(undefined, false);
  const uiAbort = new AbortController();
  let selectCalled = false;
  await openAgyUsagePicker(
    {
      hasUI: true,
      mode: "tui",
      ui: {
        custom: async (factory: any) => {
          const fakeTui = { requestRender: () => {} };
          let resolved: unknown;
          const resultPromise = new Promise<unknown>((resolve) => {
            resolved = resolve;
          });
          let component: { dispose?: () => void } | undefined;
          try {
            component = factory(fakeTui, mockTheme, {}, (val: unknown) => {
              component?.dispose?.();
              (resolved as (v: unknown) => void)(val);
            });
            assert.ok(component);
            uiAbort.abort();
            return await resultPromise;
          } finally {
            component?.dispose?.();
          }
        },
        select: async () => {
          selectCalled = true;
          return "Close";
        },
        notify: (msg: string, level?: string) => {
          notifications.push({ msg, level });
        },
      },
    } as unknown as ExtensionCommandContext,
    () => new Promise(() => {}),
    uiAbort.signal,
  );
  assert.equal(selectCalled, false);
  assert.equal(notifications.length, 0);

  // 4. hasUI: true path catches stale ctx thrown from select without notifying.
  await openAgyUsagePicker(
    {
      hasUI: true,
      mode: "print",
      ui: {
        select: async () => {
          throw new Error(STALE_CTX_ERROR_MSG);
        },
        notify: (msg: string, level?: string) => {
          notifications.push({ msg, level });
        },
      },
    } as unknown as ExtensionCommandContext,
    async () => sampleReport,
  );
  assert.equal(notifications.length, 0);
});

test("formatAgyDoctorReport includes optional authStatus line cleanly", () => {
  const signedInReport = formatAgyDoctorReport({
    binary: "/usr/local/bin/agy",
    version: "1.5.28",
    authStatus: { signedIn: true, summary: "Signed in as user@example.com." },
    toolMode: "acp:pi",
    executionMode: "default",
    bridgeStatus: "running (pi-123)",
    acpConnected: true,
    bridgedToolCount: 5,
  });
  assert.match(signedInReport, /- Binary: \/usr\/local\/bin\/agy \(v1\.5\.28\)/);
  assert.match(signedInReport, /- Auth: Signed in as user@example\.com\./);
  assert.match(signedInReport, /- Tool mode: acp:pi/);

  const signedOutReport = formatAgyDoctorReport({
    binary: "/usr/local/bin/agy",
    version: "1.5.28",
    authStatus: { signedIn: false, summary: "Not signed in (run `agy login`)" },
    toolMode: "acp:agy",
    executionMode: "default",
    bridgeStatus: "idle",
    acpConnected: false,
    bridgedToolCount: 0,
  });
  assert.match(signedOutReport, /- Auth: ERROR — Not signed in \(run `agy login`\)/);
  assert.match(signedOutReport, /- Tool mode: acp:agy/);

  const omittedReport = formatAgyDoctorReport({
    binaryError: "agy missing",
    toolMode: "acp:agy",
    executionMode: "plan",
    bridgeStatus: "idle",
    acpConnected: false,
    bridgedToolCount: 0,
  });
  assert.equal(omittedReport.includes("- Auth:"), false);
  assert.match(omittedReport, /- Binary: ERROR — agy missing/);
});
