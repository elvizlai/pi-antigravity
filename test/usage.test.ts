import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import test from "node:test";
import {
  computeUsageErrorBackoffMs,
  fetchAgyUsage,
  formatAgyUsageReport,
  formatAgyUsageShort,
  formatReset,
  parseAgyUsageJson,
  remainingPercent,
  usageBar,
  usageWindowLabel,
} from "../src/acp/usage.ts";

const USAGE_JSON = `{
  "conversation_id": "",
  "status": "SUCCESS",
  "response": "Gemini Models\\tWeekly Limit Remaining\\t96%\\t2026-11-28T02:49:01Z\\n",
  "duration_seconds": 0,
  "num_turns": 0,
  "usage": { "input_tokens": 0, "output_tokens": 0, "total_tokens": 0 },
  "command": {
    "name": "usage",
    "data": {
      "description": "Within each group, models share a weekly limit and a 5-hour limit.",
      "groups": [
        {
          "name": "Gemini Models",
          "description": "Models within this group: Gemini 4 Neon, Gemini 4 Hydrogen, Orchestrator (Neon)",
          "buckets": [
            {
              "id": "gemini-weekly",
              "name": "Weekly Limit Remaining",
              "window": "weekly",
              "remaining_fraction": 0.9623777270317078,
              "reset_time": "2026-11-28T02:49:01Z"
            },
            {
              "id": "gemini-5h",
              "name": "Five Hour Limit Remaining",
              "window": "5h",
              "remaining_fraction": 0.8795106410980225,
              "reset_time": "2026-11-21T07:49:01Z"
            }
          ]
        },
        {
          "name": "Claude and GPT models",
          "description": "Models within this group: Claude Opus 5.5, Claude Sonnet 5.5, GPT-OSS 120B",
          "buckets": [
            {
              "id": "3p-weekly",
              "name": "Weekly Limit Remaining",
              "window": "weekly",
              "remaining_fraction": 1
            },
            {
              "id": "3p-5h",
              "name": "Five Hour Limit Remaining",
              "window": "5h",
              "remaining_fraction": 1
            }
          ]
        }
      ]
    }
  }
}`;

test("parseAgyUsageJson parses groups and rejects invalid payloads", () => {
  const report = parseAgyUsageJson(USAGE_JSON);
  assert.equal(report.groups.length, 2);
  assert.equal(report.groups[0]?.name, "Gemini Models");
  assert.equal(report.groups[0]?.buckets[0]?.id, "gemini-weekly");
  assert.equal(report.groups[0]?.buckets[0]?.remainingFraction, 0.9623777270317078);
  assert.equal(report.groups[1]?.buckets[1]?.resetTime, undefined);

  assert.throws(() => parseAgyUsageJson("not-json"), /not valid JSON/);
  assert.throws(
    () => parseAgyUsageJson(JSON.stringify({ status: "ERROR", error: "not logged in" })),
    /not logged in/,
  );
  assert.throws(
    () => parseAgyUsageJson(JSON.stringify({ status: "SUCCESS", command: { name: "tasks" } })),
    /expected usage command/,
  );
  assert.throws(
    () =>
      parseAgyUsageJson(
        JSON.stringify({ status: "SUCCESS", command: { name: "usage", data: { groups: [] } } }),
      ),
    /no quota groups/,
  );
});

test("remainingPercent, usageBar, usageWindowLabel, and formatReset handle epoch sentinels", () => {
  assert.equal(remainingPercent(0.8795106410980225), 88);
  assert.equal(remainingPercent(1.5), 100);
  assert.equal(remainingPercent(-0.2), 0);
  assert.equal(usageBar(0.5, 4), "[██░░]");

  assert.equal(
    usageWindowLabel({
      id: "gemini-5h",
      name: "Five Hour Limit Remaining",
      window: "5h",
      remainingFraction: 1,
    }),
    "5h limit",
  );
  assert.equal(
    usageWindowLabel({
      id: "gemini-weekly",
      name: "Weekly Limit Remaining",
      window: "weekly",
      remainingFraction: 1,
    }),
    "Weekly limit",
  );

  const now = new Date(2026, 10, 21, 12, 0, 0);
  const laterToday = new Date(2026, 10, 21, 15, 49, 0);
  const nextWeek = new Date(2026, 10, 28, 10, 49, 0);
  assert.equal(formatReset(laterToday.toISOString(), now), "15:49");
  assert.equal(formatReset(nextWeek.toISOString(), now), "10:49 on 28 Nov");
  assert.equal(formatReset("not-a-date", now), undefined);
  assert.equal(formatReset("1970-01-01T00:00:00Z", now), undefined);
});

test("formatAgyUsageReport renders bars, percentages, and omits missing reset times", () => {
  const report = parseAgyUsageJson(USAGE_JSON);
  const now = new Date("2026-11-21T07:24:01Z");
  const lines = formatAgyUsageReport(report, now).split("\n");
  assert.equal(lines[0], "Gemini Models");
  assert.match(lines[1] ?? "", /^ {2}5h limit:\s+\[█+░*\] 88% left · resets /);
  assert.match(lines[3] ?? "", /^ {2}Weekly limit:\s+\[█+░*\] 96% left · resets /);
  assert.equal(lines[5], "Claude and GPT models");
  assert.match(lines[6] ?? "", /^ {2}5h limit:\s+\[█{20}\] 100% left$/);
  assert.match(lines[8] ?? "", /^ {2}Weekly limit:\s+\[█{20}\] 100% left$/);
});

test("formatAgyUsageShort selects model group and paints warning/error pace", () => {
  const report = parseAgyUsageJson(USAGE_JSON);
  const now = new Date("2026-11-21T07:24:01Z");
  assert.equal(formatAgyUsageShort(report, "gemini-4-hydrogen", now), "25m:88% · 7d:96%");
  assert.equal(formatAgyUsageShort(report, "orchestrator-neon", now), "25m:88% · 7d:96%");
  assert.equal(formatAgyUsageShort(report, "claude-opus-5-5", now), "5h 100% · weekly 100%");
  assert.equal(formatAgyUsageShort(report, "gpt-oss-120b-medium", now), "5h 100% · weekly 100%");

  const paint = (level: string, text: string) => `<${level}>${text}</${level}>`;
  const paced = formatAgyUsageShort(
    {
      groups: [
        {
          name: "Gemini Models",
          buckets: [
            {
              id: "5h",
              name: "5h",
              window: "5h",
              remainingFraction: 0.05,
              resetTime: "2026-11-21T00:05:00Z",
            },
            {
              id: "weekly",
              name: "Weekly",
              window: "weekly",
              remainingFraction: 0.38,
              resetTime: "2026-11-26T00:00:00Z",
            },
          ],
        },
      ],
    },
    "gemini-4-hydrogen",
    new Date("2026-11-21T00:00:00Z"),
    paint,
  );
  assert.equal(paced, "<error>5m:5%</error> · <warning>5d:38%</warning>");
});

test("fetchAgyUsage invokes agy usage, surfaces errors, and honors AbortSignal", async () => {
  const makeSpawn = (
    onSpawn: (file: string, args: readonly string[]) => void,
    exitCode: number,
    stdout = "",
    stderr = "",
  ) =>
    ((file: string, args: readonly string[]) => {
      onSpawn(file, args);
      const child = new EventEmitter() as EventEmitter & {
        stdout: PassThrough;
        stderr: PassThrough;
      };
      child.stdout = new PassThrough();
      child.stderr = new PassThrough();
      queueMicrotask(() => {
        if (stdout) child.stdout.write(stdout);
        if (stderr) child.stderr.write(stderr);
        child.emit("close", exitCode);
      });
      return child;
    }) as never;

  let capturedFile: string | undefined;
  let capturedArgs: readonly string[] | undefined;
  const directReport = await fetchAgyUsage({
    binary: "agy-test",
    spawnOverride: makeSpawn(
      (file, args) => {
        capturedFile = file;
        capturedArgs = args;
      },
      0,
      USAGE_JSON,
    ),
  });
  assert.equal(capturedFile, "agy-test");
  assert.deepEqual(capturedArgs, ["usage", "--output-format", "json"]);
  assert.equal(directReport.groups.length, 2);

  const resolvedReport = await fetchAgyUsage({
    checkBinary: async () => ({ binary: "agy-1528", version: "1.5.28" }),
    spawnOverride: makeSpawn(
      (file, args) => {
        capturedFile = file;
        capturedArgs = args;
      },
      0,
      USAGE_JSON,
    ),
  });
  assert.equal(capturedFile, "agy-1528");
  assert.deepEqual(capturedArgs, ["usage", "--output-format", "json"]);
  assert.equal(resolvedReport.groups.length, 2);

  await assert.rejects(
    () =>
      fetchAgyUsage({
        binary: "agy-test",
        spawnOverride: makeSpawn(
          () => {},
          1,
          "",
          "Error: Please sign in to view account usage. Launch the CLI without arguments to sign in.\n",
        ),
      }),
    /Please sign in to view account usage/,
  );

  await assert.rejects(
    () =>
      fetchAgyUsage({
        binary: "agy-test",
        spawnOverride: makeSpawn(
          () => {},
          1,
          JSON.stringify({ status: "ERROR", error: "usage unavailable" }),
          "stderr fallback\n",
        ),
      }),
    (err: unknown) => err instanceof Error && err.message === "usage unavailable",
  );

  let checkCalled = false;
  await assert.rejects(
    () =>
      fetchAgyUsage({
        binary: "agy-test",
        signal: AbortSignal.abort(),
        checkBinary: async () => {
          checkCalled = true;
          return { binary: "agy-test", version: "1.5.28" };
        },
      }),
    (err: unknown) => err instanceof Error && err.name === "AbortError",
  );
  assert.equal(checkCalled, false);
});

test("agy 1.5.28 omitted remaining_fraction buckets preserve unavailable status cleanly", () => {
  const unavailableJson = JSON.stringify({
    status: "SUCCESS",
    command: {
      name: "usage",
      data: {
        groups: [
          {
            name: "Gemini Models",
            description: "Models within this group: Gemini 4 Neon",
            buckets: [
              {
                id: "gemini-weekly",
                name: "Weekly Limit Remaining",
                window: "weekly",
                reset_time: "2026-11-28T02:49:01Z",
              },
              {
                id: "gemini-5h",
                name: "Five Hour Limit Remaining",
                window: "5h",
                remaining_fraction: 0.75,
                reset_time: "2026-11-21T07:49:01Z",
              },
            ],
          },
          {
            name: "Claude and GPT models",
            description: "Models within this group: Claude Opus 5.5",
            buckets: [
              {
                id: "3p-5h",
                name: "Five Hour Limit Remaining",
                window: "5h",
              },
            ],
          },
        ],
      },
    },
  });

  const report = parseAgyUsageJson(unavailableJson);
  assert.equal(report.groups.length, 2);
  assert.equal(report.groups[0]?.buckets.length, 2);
  assert.equal(report.groups[0]?.buckets[0]?.remainingFraction, undefined);
  assert.equal(report.groups[0]?.buckets[1]?.remainingFraction, 0.75);
  assert.equal(report.groups[1]?.buckets.length, 1);
  assert.equal(report.groups[1]?.buckets[0]?.remainingFraction, undefined);

  const now = new Date("2026-11-21T07:24:01Z");
  const rendered = formatAgyUsageReport(report, now).split("\n");
  assert.equal(rendered[0], "Gemini Models");
  assert.match(rendered[1] ?? "", /^ {2}5h limit:\s+\[█+░*\] 75% left · resets /);
  assert.match(rendered[3] ?? "", /^ {2}Weekly limit:\s+quota info unavailable · resets /);
  assert.equal(rendered[5], "Claude and GPT models");
  assert.match(rendered[6] ?? "", /^ {2}5h limit:\s+quota info unavailable$/);

  assert.equal(formatAgyUsageShort(report, "gemini-4-neon", now), "25m:75%");
  assert.equal(formatAgyUsageShort(report, "claude-opus-5-5", now), "");
});

test("agy 1.5.29 counted remaining_amount buckets render cleanly and computeUsageErrorBackoffMs caps backoff", () => {
  const countedJson = JSON.stringify({
    status: "SUCCESS",
    command: {
      name: "usage",
      data: {
        groups: [
          {
            name: "Gemini Models",
            description: "Models within this group: Gemini 4 Neon",
            buckets: [
              {
                id: "gemini-5h",
                name: "Five Hour Limit Remaining",
                window: "5h",
                remaining_fraction: 0.75,
                reset_time: "2026-11-21T07:49:01Z",
              },
              {
                id: "gemini-weekly",
                name: "Weekly Limit Remaining",
                window: "weekly",
                remaining_amount: 12,
                reset_time: "2026-11-28T02:49:01Z",
              },
            ],
          },
          {
            name: "Claude and GPT models",
            description: "Models within this group: Claude Opus 5.5",
            buckets: [
              {
                id: "3p-5h",
                name: "Five Hour Limit Remaining",
                window: "5h",
                remaining_amount: 0,
              },
              {
                id: "3p-weekly",
                name: "Weekly Limit Remaining",
                window: "weekly",
              },
            ],
          },
        ],
      },
    },
  });

  const report = parseAgyUsageJson(countedJson);
  assert.equal(report.groups[0]?.buckets[1]?.remainingFraction, undefined);
  assert.equal(report.groups[0]?.buckets[1]?.remainingAmount, 12);
  assert.equal(report.groups[1]?.buckets[0]?.remainingAmount, 0);
  assert.equal(report.groups[1]?.buckets[1]?.remainingAmount, undefined);

  const now = new Date("2026-11-21T07:24:01Z");
  const rendered = formatAgyUsageReport(report, now).split("\n");
  assert.match(rendered[1] ?? "", /^ {2}5h limit:\s+\[█+░*\] 75% left · resets /);
  assert.match(rendered[3] ?? "", /^ {2}Weekly limit:\s+12 remaining · resets /);
  assert.match(rendered[6] ?? "", /^ {2}5h limit:\s+0 remaining$/);
  assert.match(rendered[8] ?? "", /^ {2}Weekly limit:\s+quota info unavailable$/);

  const paint = (level: string, text: string) => `<${level}>${text}</${level}>`;
  assert.equal(formatAgyUsageShort(report, "gemini-4-neon", now, paint), "25m:75% · 7d:12 left");
  assert.equal(
    formatAgyUsageShort(report, "claude-opus-5-5", now, paint),
    "<error>5h 0 left</error>",
  );

  // Mixed buckets in the same window pick the more constrained one (0 remaining beats positive fraction).
  const mixedZero = formatAgyUsageShort(
    {
      groups: [
        {
          name: "A",
          buckets: [{ id: "5h-a", name: "5h", window: "5h", remainingFraction: 0.5 }],
        },
        {
          name: "B",
          buckets: [{ id: "5h-b", name: "5h", window: "5h", remainingAmount: 0 }],
        },
      ],
    },
    undefined,
    now,
    paint,
  );
  assert.equal(mixedZero, "<error>5h 0 left</error>");

  assert.equal(computeUsageErrorBackoffMs(1), 60_000);
  assert.equal(computeUsageErrorBackoffMs(2), 120_000);
  assert.equal(computeUsageErrorBackoffMs(3), 240_000);
  assert.equal(computeUsageErrorBackoffMs(4), 480_000);
  assert.equal(computeUsageErrorBackoffMs(5), 900_000);
  assert.equal(computeUsageErrorBackoffMs(10), 900_000);
});

test("agy 1.5.30 informational-only quota groups and top-level description render cleanly", () => {
  const informationalGroupsJson = JSON.stringify({
    status: "SUCCESS",
    command: {
      name: "usage",
      data: {
        groups: [
          {
            name: "Shared Workspace Pool",
            description: "Usage is shared across your Google Workspace organization.",
            buckets: [],
          },
          {
            name: "Other Pool",
            buckets: [],
          },
        ],
      },
    },
  });

  const report = parseAgyUsageJson(informationalGroupsJson);
  assert.equal(report.groups.length, 2);
  assert.equal(
    formatAgyUsageReport(report),
    [
      "Shared Workspace Pool",
      "  Usage is shared across your Google Workspace organization.",
      "",
      "Other Pool",
      "  quota info unavailable",
    ].join("\n"),
  );
  assert.equal(formatAgyUsageShort(report, "gemini-4-neon"), "");

  const topLevelDescriptionJson = JSON.stringify({
    status: "SUCCESS",
    command: {
      name: "usage",
      data: {
        description: "Shared enterprise pool; no per-model buckets apply.",
        groups: [],
      },
    },
  });

  const topLevelReport = parseAgyUsageJson(topLevelDescriptionJson);
  assert.equal(topLevelReport.groups.length, 0);
  assert.equal(
    formatAgyUsageReport(topLevelReport),
    "Shared enterprise pool; no per-model buckets apply.",
  );
  assert.equal(formatAgyUsageShort(topLevelReport), "");

  assert.throws(
    () =>
      parseAgyUsageJson(
        JSON.stringify({ status: "SUCCESS", command: { name: "usage", data: { groups: [] } } }),
      ),
    /no quota groups/,
  );
});
