import assert from "node:assert/strict";
import test from "node:test";
import {
  type AgyToolView,
  acpUpdateToActivity,
  extractAcpConfigOptionUpdate,
  extractAcpToolOutput,
  isBridgedMcpTool,
  normalizeAcpPromptUsage,
} from "../src/acp/events.ts";
import {
  AgyQuotaTurnTracker,
  isAgyQuotaError,
  isStaleAgyModelCatalogError,
  isTransientAgyNotFoundError,
  parseAgyErrorBanner,
} from "../src/acp/quota.ts";

test("acpUpdateToActivity normalizes thought, text, context usage, locations, and content-first tool updates", () => {
  const tools = new Map<string, AgyToolView>();

  assert.deepEqual(
    acpUpdateToActivity(
      {
        sessionUpdate: "agent_thought_chunk",
        content: { type: "text", text: "pondering" },
      },
      tools,
    ),
    { type: "thinking_delta", text: "pondering" },
  );

  assert.deepEqual(
    acpUpdateToActivity(
      {
        sessionUpdate: "agent_thought_chunk",
        content: { type: "text", text: "pondering" },
        messageId: "step-1",
      },
      tools,
    ),
    { type: "thinking_delta", text: "pondering", messageId: "step-1" },
  );

  assert.deepEqual(
    acpUpdateToActivity(
      {
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: "answer" },
      },
      tools,
    ),
    { type: "text_delta", text: "answer" },
  );

  assert.deepEqual(
    acpUpdateToActivity(
      {
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: "final" },
        messageId: "step-2",
      },
      tools,
    ),
    { type: "text_delta", text: "final", messageId: "step-2" },
  );

  assert.deepEqual(
    acpUpdateToActivity(
      {
        sessionUpdate: "usage_update",
        used: 1200,
        size: 10000,
      },
      tools,
    ),
    { type: "context_usage", usedTokens: 1200, sizeTokens: 10000 },
  );

  const started = acpUpdateToActivity(
    {
      sessionUpdate: "tool_call",
      toolCallId: "tc-1",
      title: "Edit a.ts",
      kind: "edit",
      locations: [{ path: "a.ts", line: 12 }],
      status: "in_progress",
      rawInput: { path: "a.ts" },
    },
    tools,
    1000,
  );
  assert.equal(started?.type, "tool_start");
  if (started?.type === "tool_start") {
    assert.equal(started.title, "Edit a.ts");
    assert.equal(started.kind, "edit");
    assert.deepEqual(started.locations, [{ path: "a.ts", line: 12 }]);
  }

  const done = acpUpdateToActivity(
    {
      sessionUpdate: "tool_call_update",
      toolCallId: "tc-1",
      status: "completed",
      content: [{ type: "diff", path: "a.ts", oldText: "old", newText: "new" }],
    },
    tools,
    2500,
  );
  assert.equal(done?.type, "tool_done");
  if (done?.type === "tool_done") {
    assert.equal(done.durationSeconds, 1.5);
    assert.equal(done.output, "diff: a.ts -1 lines +1 lines");
  }

  assert.equal(
    extractAcpToolOutput({ output: "fallback raw" }, [
      { type: "content", content: { type: "text", text: "standard content" } },
    ]),
    "standard content",
  );
  assert.equal(
    extractAcpToolOutput(undefined, [
      { type: "diff", path: "a.ts", oldText: "old1", newText: "new1\nnew2" },
      { type: "diff", path: "a.ts", oldText: "old3\nold4", newText: "new3" },
    ]),
    "diff: a.ts -1 lines +2 lines\ndiff: a.ts -2 lines +1 lines",
  );
  assert.equal(
    extractAcpToolOutput(undefined, [
      { type: "diff", path: "new.ts", oldText: "", newText: "a\nb" },
    ]),
    "diff: new.ts +2 lines",
  );
  assert.equal(
    extractAcpToolOutput(undefined, [
      { type: "diff", path: "del.ts", oldText: "a\nb", newText: "" },
    ]),
    "diff: del.ts -2 lines",
  );
  assert.equal(
    extractAcpToolOutput(undefined, [{ type: "diff", path: "noop.ts", oldText: "", newText: "" }]),
    "diff: noop.ts",
  );
  assert.equal(extractAcpToolOutput({ output: "fallback raw" }, undefined), "fallback raw");
});

test("normalizeAcpPromptUsage and isBridgedMcpTool work across standard ACP shapes", () => {
  assert.deepEqual(
    normalizeAcpPromptUsage({
      inputTokens: 100,
      outputTokens: 50,
      cachedReadTokens: 20,
      thoughtTokens: 12,
      totalTokens: 170,
    }),
    {
      inputTokens: 100,
      outputTokens: 50,
      cachedReadTokens: 20,
      cachedWriteTokens: undefined,
      thoughtTokens: 12,
      totalTokens: 170,
    },
  );
  assert.equal(normalizeAcpPromptUsage({}), undefined);

  assert.equal(isBridgedMcpTool({ name: "pi__read" }, "pi-1234"), true);
  assert.equal(isBridgedMcpTool({ title: "Run pi__edit" }, "pi-1234"), true);
  assert.equal(isBridgedMcpTool({ name: "mcp_pi_1234_bash" }, "pi-1234"), true);
  assert.equal(isBridgedMcpTool({ title: "pi-1234/pi__read" }, "pi-1234"), true);
  assert.equal(isBridgedMcpTool({ title: "read pi-1234.txt" }, "pi-1234"), false);
  assert.equal(isBridgedMcpTool({ title: "Run command" }, "pi-1234"), false);

  assert.deepEqual(
    extractAcpConfigOptionUpdate({
      sessionUpdate: "config_option_update",
      configOptions: [
        {
          id: "model",
          category: "model",
          type: "select",
          currentValue: "gemini-4-carbon",
          options: [
            { value: "gemini-4-carbon", name: "Gemini 4 Carbon", description: "Default" },
            { value: "", name: "Invalid" },
          ],
        },
        { id: "", type: "select" },
      ],
    }),
    [
      {
        id: "model",
        category: "model",
        type: "select",
        currentValue: "gemini-4-carbon",
        options: [{ value: "gemini-4-carbon", name: "Gemini 4 Carbon", description: "Default" }],
      },
    ],
  );
  assert.equal(
    extractAcpConfigOptionUpdate({ sessionUpdate: "agent_message_chunk", content: { text: "hi" } }),
    undefined,
  );
  assert.equal(
    extractAcpConfigOptionUpdate({ sessionUpdate: "config_option_update", configOptions: [] }),
    undefined,
  );
});

test("quota messages take precedence over API errors and preserve reset text", () => {
  for (const message of [
    "Individual quota reached for gemini-4-neon. Resets in 2h 15m.",
    "Your organization's prepaid balance is insufficient. Contact your administrator to add funds.",
    "Your AI credits balance is too low to continue.",
    "5-hour usage limit reached. Resets in 2h 15m.",
    "5-hour third-party usage limit reached",
    "NON_RETRYABLE_QUOTA_EXCEEDED (code 429): Request denied due to account limit.",
  ]) {
    assert.equal(isAgyQuotaError(message), true, message);
    for (const prefix of ["", "⚠ "]) {
      assert.deepEqual(parseAgyErrorBanner(prefix + message), { kind: "quota", message });
    }
  }

  for (const message of [
    "Usage limit reached",
    "RESOURCE_EXHAUSTED (code 429): 5-hour usage limit reached",
    "Our servers are experiencing high traffic right now, please try again in a minute. (RESOURCE_EXHAUSTED (code 429): 5-hour third-party usage limit reached)",
  ]) {
    assert.deepEqual(parseAgyErrorBanner(`⚠ ${message}`), { kind: "quota", message });
  }
  for (const error of [
    "You have exhausted your capacity for this model",
    "You have exhausted your quota on this model.",
    "quota_exceeded",
  ]) {
    assert.equal(isAgyQuotaError(error), true, error);
  }
  for (const message of ["file limit reached", "rate limit reached"]) {
    assert.equal(isAgyQuotaError(message), false);
    assert.equal(parseAgyErrorBanner(`⚠ ${message}`), undefined);
  }
  for (const text of [
    "The CLI now shows 5-hour usage limit reached in that case.",
    "Usage limit reached is the title.",
    "The quota exceeded error happens when a limit is hit.",
    "⚠ note: ordinary lowercase note",
  ]) {
    assert.equal(parseAgyErrorBanner(text), undefined, text);
  }
});

test("API banners require a warning and preserve user-facing instructions and action links", () => {
  const billingUrl = `https://console.cloud.google.com/billing?token=${"a".repeat(620)}`;
  for (const message of [
    "FAILED_PRECONDITION (code 400): User location is not supported.",
    "Verification Required\n\nVerify your account: https://accounts.google.com/signin/v2/challenge",
    "Your account is blocked due to a Terms of Service violation.\n\nSubmit an appeal: https://support.google.com/accounts/contact/suspended",
    `Action required on your Cloud Billing account.\n\nUpdate billing: ${billingUrl}`,
    "PERMISSION_DENIED (code 403): Access denied.\n\nSubmit an appeal: https://support.google.com/cloud/answer/123",
    "Access to the Gemini API has been suspended for violating the Terms of Service.\n\nSubmit Appeal: https://support.google.com/gemini/contact/appeal?id=xyz",
    "Our servers are experiencing high traffic right now, please try again in a minute. (UNAVAILABLE (code 503): overloaded)",
    "This Google Account doesn't have access to Antigravity. If this is a work or school account, contact your administrator, or sign in with another account.",
    "This account is not eligible for Antigravity.",
    "Your account is not eligible for Gemini Code Assist at this time.",
    "Your account is still under provisioning.\nThis usually takes about 30 seconds. Please try again later.",
  ]) {
    assert.deepEqual(parseAgyErrorBanner(`⚠ ${message}`), { kind: "api_error", message });
    assert.equal(parseAgyErrorBanner(message), undefined, message);
  }
  assert.equal(parseAgyErrorBanner(`⚠ Verification Required ${"b".repeat(1500)}`), undefined);
  assert.equal(parseAgyErrorBanner("⚠ Verification Required\n2\n3\n4\n5\n6"), undefined);
});

test("only a final step without reasoning or usage can be a banner", () => {
  const tracker = new AgyQuotaTurnTracker();
  const usage = { totalTokens: 50_000, outputTokens: 500 };
  const warning = "⚠ Individual quota reached.";
  tracker.noteText(warning);
  assert.equal(tracker.detectTurnErrorBanner(usage), undefined);
  tracker.ruleOutBanner();
  tracker.noteText(warning);
  assert.equal(tracker.detectTurnErrorBanner(), undefined);

  // Cumulative usage from a previous tool step does not prove the last step succeeded.
  tracker.noteToolActivity();
  tracker.noteText(warning);
  assert.deepEqual(tracker.detectTurnErrorBanner(usage), {
    kind: "quota",
    message: "Individual quota reached.",
  });
  tracker.ruleOutBanner();
  assert.equal(tracker.detectTurnErrorBanner(usage), undefined);
});

test("only exact routing failures and internal placeholders warrant special recovery", () => {
  for (const suffix of ["", "."]) {
    assert.equal(
      isTransientAgyNotFoundError(`NOT_FOUND (code 404): Requested entity was not found${suffix}`),
      true,
    );
  }
  assert.equal(isTransientAgyNotFoundError("NOT_FOUND (code 404): Model foo not found."), false);
  for (const prefix of [
    "agent executor error: generating and executing",
    "failed to construct executor",
  ]) {
    const message = `${prefix}: unknown model key MODEL_PLACEHOLDER_M533: model not found`;
    assert.deepEqual(parseAgyErrorBanner(`⚠ ${message}`), { kind: "api_error", message });
    assert.equal(isStaleAgyModelCatalogError(message), true);
  }
  assert.equal(
    isStaleAgyModelCatalogError(
      "failed to construct executor: unknown model key custom-typo: model not found",
    ),
    false,
  );
  assert.equal(
    isStaleAgyModelCatalogError("failed to construct executor: permission denied"),
    false,
  );
});
