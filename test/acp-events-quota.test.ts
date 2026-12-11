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
  classifyAgyApiError,
  isAgyQuotaError,
  isStaleAgyModelCatalogError,
  isTransientAgyNotFoundError,
  parseAgyErrorBanner,
  parseAgyQuotaNotice,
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

test("quota detection catches fake end_turn quota banners while avoiding prose false positives", () => {
  const banner = parseAgyQuotaNotice(
    "⚠ Individual quota reached for gemini-4-neon. Resets in 2h 15m.",
  );
  assert.deepEqual(banner, {
    message: "Individual quota reached for gemini-4-neon. Resets in 2h 15m.",
    resetsIn: "2h 15m",
  });
  assert.equal(isAgyQuotaError("You have exhausted your capacity for this model"), true);
  assert.equal(isAgyQuotaError("You have exhausted your quota on this model."), true);
  assert.equal(
    isAgyQuotaError(
      "Your organization's prepaid balance is insufficient. Contact your administrator to add funds.",
    ),
    true,
  );
  assert.deepEqual(
    parseAgyQuotaNotice(
      "Your organization's prepaid balance is insufficient. Contact your administrator to add funds.",
    ),
    {
      message:
        "Your organization's prepaid balance is insufficient. Contact your administrator to add funds.",
      resetsIn: undefined,
    },
  );

  const prepaidTracker = new AgyQuotaTurnTracker();
  prepaidTracker.noteText(
    "⚠ Your organization's prepaid balance is insufficient. Contact your administrator to add funds.",
  );
  assert.deepEqual(prepaidTracker.detectTurnErrorBanner({ totalTokens: 0, outputTokens: 0 }), {
    kind: "quota",
    message:
      "Your organization's prepaid balance is insufficient. Contact your administrator to add funds.",
    resetsIn: undefined,
  });

  const tracker = new AgyQuotaTurnTracker();
  tracker.noteText("⚠ Individual quota reached. Resets in 10m.");
  const quotaNotice = tracker.detectTurnErrorBanner({ totalTokens: 0, outputTokens: 0 });
  assert.equal(quotaNotice?.kind, "quota");
  assert.equal(quotaNotice?.kind === "quota" ? quotaNotice.resetsIn : undefined, "10m");

  const realTurn = new AgyQuotaTurnTracker();
  realTurn.noteThought();
  realTurn.noteText("⚠ Individual quota reached is what agy prints.");
  assert.equal(realTurn.detectTurnErrorBanner({ totalTokens: 0, outputTokens: 0 }), undefined);

  assert.equal(
    parseAgyErrorBanner("⚠ FAILED_PRECONDITION (code 400): User location is not supported.")?.kind,
    "api_error",
  );

  // Cumulative promptUsage from earlier tool waves must not suppress final-step error banners.
  const failedAfterTools = new AgyQuotaTurnTracker();
  failedAfterTools.noteToolActivity();
  failedAfterTools.noteText(
    "\n⚠ FAILED_PRECONDITION (code 400): User location is not supported for the API use.\n",
  );
  assert.deepEqual(
    failedAfterTools.detectTurnErrorBanner({ totalTokens: 1_400_423, outputTokens: 25_705 }),
    {
      kind: "api_error",
      message: "FAILED_PRECONDITION (code 400): User location is not supported for the API use.",
    },
  );

  const quotaAfterTools = new AgyQuotaTurnTracker();
  quotaAfterTools.noteToolActivity();
  quotaAfterTools.noteText("⚠ Individual quota reached. Resets in 2h.");
  assert.deepEqual(
    quotaAfterTools.detectTurnErrorBanner({ totalTokens: 50_000, outputTokens: 500 }),
    {
      kind: "quota",
      message: "Individual quota reached. Resets in 2h.",
      resetsIn: "2h",
    },
  );

  // Final step with its own thought/usage update is legitimate prose, not an error banner.
  const validWithQuote = new AgyQuotaTurnTracker();
  validWithQuote.noteToolActivity();
  validWithQuote.noteUsageUpdate();
  validWithQuote.noteText("⚠ FAILED_PRECONDITION (code 400): User location is not supported.");
  assert.equal(
    validWithQuote.detectTurnErrorBanner({ totalTokens: 50_000, outputTokens: 500 }),
    undefined,
  );

  // Transient NOT_FOUND (code 404) classification and tool activity tracking.
  assert.equal(
    isTransientAgyNotFoundError("NOT_FOUND (code 404): Requested entity was not found."),
    true,
  );
  assert.equal(
    isTransientAgyNotFoundError("NOT_FOUND (code 404): Requested entity was not found"),
    true,
  );
  assert.equal(isTransientAgyNotFoundError("NOT_FOUND (code 404): Model foo not found."), false);
  assert.equal(
    isTransientAgyNotFoundError("FAILED_PRECONDITION (code 400): User location is not supported."),
    false,
  );

  const progressTracker = new AgyQuotaTurnTracker();
  assert.equal(progressTracker.hasToolActivity, false);
  progressTracker.noteToolActivity();
  assert.equal(progressTracker.hasToolActivity, true);

  // Stale worker model catalog executor error banners and prose false-positive guards.
  const midTurnExecutorBanner =
    "\n⚠ agent executor error: generating and executing: unknown model key MODEL_PLACEHOLDER_M533: model not found\n";
  const constructExecutorBanner =
    "\n⚠ failed to construct executor: unknown model key MODEL_PLACEHOLDER_M533: model not found\n";
  assert.deepEqual(parseAgyErrorBanner(midTurnExecutorBanner), {
    kind: "api_error",
    message:
      "agent executor error: generating and executing: unknown model key MODEL_PLACEHOLDER_M533: model not found",
  });
  assert.deepEqual(parseAgyErrorBanner(constructExecutorBanner), {
    kind: "api_error",
    message:
      "failed to construct executor: unknown model key MODEL_PLACEHOLDER_M533: model not found",
  });
  assert.equal(parseAgyErrorBanner("⚠ note: ordinary lowercase note"), undefined);

  const staleAfterTools = new AgyQuotaTurnTracker();
  staleAfterTools.noteToolActivity();
  staleAfterTools.noteText(midTurnExecutorBanner);
  assert.deepEqual(
    staleAfterTools.detectTurnErrorBanner({ totalTokens: 165_000, outputTokens: 200 }),
    {
      kind: "api_error",
      message:
        "agent executor error: generating and executing: unknown model key MODEL_PLACEHOLDER_M533: model not found",
    },
  );

  const staleCold = new AgyQuotaTurnTracker();
  staleCold.noteText(constructExecutorBanner);
  assert.deepEqual(staleCold.detectTurnErrorBanner({ totalTokens: 0, outputTokens: 0 }), {
    kind: "api_error",
    message:
      "failed to construct executor: unknown model key MODEL_PLACEHOLDER_M533: model not found",
  });

  const thoughtNotBanner = new AgyQuotaTurnTracker();
  thoughtNotBanner.noteThought();
  thoughtNotBanner.noteText(constructExecutorBanner);
  assert.equal(
    thoughtNotBanner.detectTurnErrorBanner({ totalTokens: 0, outputTokens: 0 }),
    undefined,
  );

  const usageNotBanner = new AgyQuotaTurnTracker();
  usageNotBanner.noteToolActivity();
  usageNotBanner.noteUsageUpdate();
  usageNotBanner.noteText(midTurnExecutorBanner);
  assert.equal(
    usageNotBanner.detectTurnErrorBanner({ totalTokens: 165_000, outputTokens: 200 }),
    undefined,
  );

  assert.equal(
    isStaleAgyModelCatalogError(
      "agent executor error: generating and executing: unknown model key MODEL_PLACEHOLDER_M533: model not found",
    ),
    true,
  );
  assert.equal(
    isStaleAgyModelCatalogError(
      "failed to construct executor: unknown model key MODEL_PLACEHOLDER_M533: model not found",
    ),
    true,
  );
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

test("HTTP 403 appeal-link, user-friendly HTTP, and AI credits banners are detected safely", () => {
  // AI credits balance exhaustion maps to quota across direct checks and turn tracker.
  const creditsMessage = "Your AI credits balance is too low to continue.";
  assert.equal(isAgyQuotaError(creditsMessage), true);
  assert.deepEqual(parseAgyQuotaNotice(creditsMessage), {
    message: creditsMessage,
    resetsIn: undefined,
  });
  const creditsTracker = new AgyQuotaTurnTracker();
  creditsTracker.noteText(`\n⚠ ${creditsMessage}\n`);
  assert.deepEqual(creditsTracker.detectTurnErrorBanner({ totalTokens: 0, outputTokens: 0 }), {
    kind: "quota",
    message: creditsMessage,
    resetsIn: undefined,
  });

  // Mid-turn HTTP 403 banners with appended appeal / verification / billing action links.
  const verifyBanner =
    "⚠ Verification Required\n\nVerify your account: https://accounts.google.com/signin/v2/challenge";
  assert.deepEqual(parseAgyErrorBanner(verifyBanner), {
    kind: "api_error",
    message:
      "Verification Required\n\nVerify your account: https://accounts.google.com/signin/v2/challenge",
  });

  const tosBanner =
    "⚠ Your account is blocked due to a Terms of Service violation.\n\nSubmit an appeal: https://support.google.com/accounts/contact/suspended";
  assert.deepEqual(parseAgyErrorBanner(tosBanner), {
    kind: "api_error",
    message:
      "Your account is blocked due to a Terms of Service violation.\n\nSubmit an appeal: https://support.google.com/accounts/contact/suspended",
  });

  const longUrl = `https://console.cloud.google.com/billing?project=example&token=${"a".repeat(620)}`;
  const longBillingBanner = `⚠ Action required on your Cloud Billing account.\n\nUpdate billing: ${longUrl}`;
  assert.ok(longBillingBanner.length > 600);
  assert.deepEqual(parseAgyErrorBanner(longBillingBanner), {
    kind: "api_error",
    message: `Action required on your Cloud Billing account.\n\nUpdate billing: ${longUrl}`,
  });

  const code403Banner =
    "⚠ PERMISSION_DENIED (code 403): Access denied.\n\nSubmit an appeal: https://support.google.com/cloud/answer/123";
  assert.deepEqual(parseAgyErrorBanner(code403Banner), {
    kind: "api_error",
    message:
      "PERMISSION_DENIED (code 403): Access denied.\n\nSubmit an appeal: https://support.google.com/cloud/answer/123",
  });

  // agy user-friendly HTTP error banners.
  const userFriendlyBanners = [
    "Our servers are experiencing high traffic right now, please try again in a minute.",
    "Our servers are experiencing high traffic right now, please try again in a minute. (UNAVAILABLE (code 503): overloaded)",
    "There was a network issue connecting to the server, please try again.",
    "The requested model was not found, or your project does not have access to it.",
    "Agent execution terminated due to error.",
  ];
  for (const body of userFriendlyBanners) {
    assert.deepEqual(parseAgyErrorBanner(`⚠ ${body}`), {
      kind: "api_error",
      message: body,
    });
  }

  // False-positive and size/line-cap guards.
  const thoughtGuard = new AgyQuotaTurnTracker();
  thoughtGuard.noteThought();
  thoughtGuard.noteText(tosBanner);
  assert.equal(thoughtGuard.detectTurnErrorBanner({ totalTokens: 0, outputTokens: 0 }), undefined);

  const usageGuard = new AgyQuotaTurnTracker();
  usageGuard.noteToolActivity();
  usageGuard.noteUsageUpdate();
  usageGuard.noteText(verifyBanner);
  assert.equal(
    usageGuard.detectTurnErrorBanner({ totalTokens: 10_000, outputTokens: 100 }),
    undefined,
  );

  const overLengthBanner = `⚠ Action required on your Cloud Billing account.\n\nUpdate billing: https://console.cloud.google.com/billing?token=${"b".repeat(1500)}`;
  assert.equal(parseAgyErrorBanner(overLengthBanner), undefined);

  const tooManyLinesBanner = [
    "⚠ Verification Required",
    "Line 2",
    "Line 3",
    "Line 4",
    "Line 5",
    "Verify your account: https://accounts.google.com/signin",
  ].join("\n");
  assert.equal(parseAgyErrorBanner(tooManyLinesBanner), undefined);
});

test("rolling 5-hour usage limit, GEMINI_API_KEY 403 ToS, auth-expired, and account access banners are detected safely", () => {
  // Direct quota checks for rolling 5-hour usage limit errors.
  assert.equal(isAgyQuotaError("5-hour usage limit reached"), true);
  assert.equal(isAgyQuotaError("5-hour third-party usage limit reached"), true);
  assert.equal(isAgyQuotaError("RESOURCE_EXHAUSTED (code 429): 5-hour usage limit reached"), true);

  // Banner classification as kind: "quota".
  assert.deepEqual(parseAgyQuotaNotice("⚠ 5-hour usage limit reached"), {
    message: "5-hour usage limit reached",
    resetsIn: undefined,
  });
  assert.deepEqual(parseAgyErrorBanner("⚠ 5-hour usage limit reached"), {
    kind: "quota",
    message: "5-hour usage limit reached",
    resetsIn: undefined,
  });

  assert.deepEqual(parseAgyQuotaNotice("⚠ 5-hour third-party usage limit reached"), {
    message: "5-hour third-party usage limit reached",
    resetsIn: undefined,
  });
  assert.deepEqual(parseAgyErrorBanner("⚠ 5-hour third-party usage limit reached"), {
    kind: "quota",
    message: "5-hour third-party usage limit reached",
    resetsIn: undefined,
  });

  assert.deepEqual(parseAgyQuotaNotice("⚠ 5-hour usage limit reached. Resets in 2h 15m."), {
    message: "5-hour usage limit reached. Resets in 2h 15m.",
    resetsIn: "2h 15m",
  });
  assert.deepEqual(parseAgyErrorBanner("⚠ 5-hour usage limit reached. Resets in 2h 15m."), {
    kind: "quota",
    message: "5-hour usage limit reached. Resets in 2h 15m.",
    resetsIn: "2h 15m",
  });

  assert.deepEqual(parseAgyQuotaNotice("5-hour usage limit reached"), {
    message: "5-hour usage limit reached",
    resetsIn: undefined,
  });
  assert.deepEqual(parseAgyErrorBanner("5-hour usage limit reached"), {
    kind: "quota",
    message: "5-hour usage limit reached",
    resetsIn: undefined,
  });

  assert.deepEqual(parseAgyQuotaNotice("5-hour third-party usage limit reached"), {
    message: "5-hour third-party usage limit reached",
    resetsIn: undefined,
  });
  assert.deepEqual(parseAgyErrorBanner("5-hour third-party usage limit reached"), {
    kind: "quota",
    message: "5-hour third-party usage limit reached",
    resetsIn: undefined,
  });

  assert.deepEqual(
    parseAgyQuotaNotice("⚠ RESOURCE_EXHAUSTED (code 429): 5-hour usage limit reached"),
    {
      message: "RESOURCE_EXHAUSTED (code 429): 5-hour usage limit reached",
      resetsIn: undefined,
    },
  );
  assert.deepEqual(
    parseAgyErrorBanner("⚠ RESOURCE_EXHAUSTED (code 429): 5-hour usage limit reached"),
    {
      kind: "quota",
      message: "RESOURCE_EXHAUSTED (code 429): 5-hour usage limit reached",
      resetsIn: undefined,
    },
  );

  const wrappedThirdParty =
    "⚠ Our servers are experiencing high traffic right now, please try again in a minute. (RESOURCE_EXHAUSTED (code 429): 5-hour third-party usage limit reached)";
  assert.deepEqual(parseAgyQuotaNotice(wrappedThirdParty), {
    message:
      "Our servers are experiencing high traffic right now, please try again in a minute. (RESOURCE_EXHAUSTED (code 429): 5-hour third-party usage limit reached)",
    resetsIn: undefined,
  });
  assert.deepEqual(parseAgyErrorBanner(wrappedThirdParty), {
    kind: "quota",
    message:
      "Our servers are experiencing high traffic right now, please try again in a minute. (RESOURCE_EXHAUSTED (code 429): 5-hour third-party usage limit reached)",
    resetsIn: undefined,
  });

  assert.deepEqual(parseAgyQuotaNotice("⚠ Usage limit reached"), {
    message: "Usage limit reached",
    resetsIn: undefined,
  });
  assert.deepEqual(parseAgyErrorBanner("⚠ Usage limit reached"), {
    kind: "quota",
    message: "Usage limit reached",
    resetsIn: undefined,
  });

  // GEMINI_API_KEY 403 ToS user-facing message above Submit Appeal link & auth-expired banner.
  const geminiTosBanner =
    "⚠ Access to the Gemini API has been suspended for violating the Terms of Service.\n\nSubmit Appeal: https://support.google.com/gemini/contact/appeal?id=xyz";
  assert.deepEqual(parseAgyErrorBanner(geminiTosBanner), {
    kind: "api_error",
    message:
      "Access to the Gemini API has been suspended for violating the Terms of Service.\n\nSubmit Appeal: https://support.google.com/gemini/contact/appeal?id=xyz",
  });

  assert.deepEqual(parseAgyErrorBanner("⚠ Authentication expired. Please log back in."), {
    kind: "api_error",
    message: "Authentication expired. Please log back in.",
  });

  // Account access / eligibility / provisioning banners.
  const accountAccessBanners = [
    "This Google Account doesn't have access to Antigravity. If this is a work or school account, contact your administrator, or sign in with another account.",
    "This account is not eligible for Antigravity.",
    "Your account is not eligible for Gemini Code Assist at this time.",
    "Your account is still under provisioning.\nThis usually takes about 30 seconds. Please try again later.",
  ];
  for (const body of accountAccessBanners) {
    assert.deepEqual(parseAgyErrorBanner(`⚠ ${body}`), {
      kind: "api_error",
      message: body,
    });
    assert.equal(parseAgyErrorBanner(body), undefined);

    const withThought = new AgyQuotaTurnTracker();
    withThought.noteThought();
    withThought.noteText(`⚠ ${body}`);
    assert.equal(withThought.detectTurnErrorBanner({ totalTokens: 0, outputTokens: 0 }), undefined);

    const withUsage = new AgyQuotaTurnTracker();
    withUsage.noteToolActivity();
    withUsage.noteUsageUpdate();
    withUsage.noteText(`⚠ ${body}`);
    assert.equal(
      withUsage.detectTurnErrorBanner({ totalTokens: 10_000, outputTokens: 100 }),
      undefined,
    );
  }

  // False-positive guards.
  assert.equal(
    parseAgyQuotaNotice("The CLI now shows 5-hour usage limit reached in that case."),
    undefined,
  );
  assert.equal(
    parseAgyErrorBanner("The CLI now shows 5-hour usage limit reached in that case."),
    undefined,
  );
  assert.equal(parseAgyQuotaNotice("Usage limit reached is the title."), undefined);
  assert.equal(parseAgyErrorBanner("Usage limit reached is the title."), undefined);

  assert.equal(parseAgyQuotaNotice("⚠ file limit reached"), undefined);
  assert.equal(isAgyQuotaError("file limit reached"), false);
  assert.equal(parseAgyQuotaNotice("⚠ rate limit reached"), undefined);
  assert.equal(isAgyQuotaError("rate limit reached"), false);

  // agy 1.5.28 NON_RETRYABLE_QUOTA_EXCEEDED errors must route as non-retryable quota errors.
  assert.deepEqual(
    parseAgyErrorBanner(
      "⚠ NON_RETRYABLE_QUOTA_EXCEEDED (code 429): Request denied due to account limit.",
    ),
    {
      kind: "quota",
      message: "NON_RETRYABLE_QUOTA_EXCEEDED (code 429): Request denied due to account limit.",
      resetsIn: undefined,
    },
  );
  assert.deepEqual(parseAgyQuotaNotice("NON_RETRYABLE_QUOTA_EXCEEDED: Daily limit reached."), {
    message: "NON_RETRYABLE_QUOTA_EXCEEDED: Daily limit reached.",
    resetsIn: undefined,
  });
  assert.equal(isAgyQuotaError("NON_RETRYABLE_QUOTA_EXCEEDED (code 429): Request denied."), true);
  assert.equal(isAgyQuotaError("quota_exceeded"), true);
  assert.equal(
    parseAgyQuotaNotice("The quota exceeded error happens when a limit is hit."),
    undefined,
  );
  assert.equal(
    parseAgyErrorBanner("The quota exceeded error happens when a limit is hit."),
    undefined,
  );

  const thoughtGuard = new AgyQuotaTurnTracker();
  thoughtGuard.noteThought();
  thoughtGuard.noteText("⚠ 5-hour usage limit reached");
  assert.equal(thoughtGuard.detectTurnErrorBanner({ totalTokens: 0, outputTokens: 0 }), undefined);

  const usageGuard = new AgyQuotaTurnTracker();
  usageGuard.noteToolActivity();
  usageGuard.noteUsageUpdate();
  usageGuard.noteText("⚠ 5-hour usage limit reached");
  assert.equal(
    usageGuard.detectTurnErrorBanner({ totalTokens: 10_000, outputTokens: 100 }),
    undefined,
  );
});

test("classifyAgyApiError routes transient banners to autoRetry and keeps auth/model/terminated deterministic", () => {
  const highTraffic = classifyAgyApiError(
    "Our servers are experiencing high traffic right now, please try again in a minute.",
  );
  assert.equal(highTraffic.category, "transient");
  assert.match(highTraffic.message, /^Upstream provider returned an error:/);
  assert.match(highTraffic.message, /experiencing high traffic right now/);

  const networkIssue = classifyAgyApiError(
    "There was a network issue connecting to the server, please try again.",
  );
  assert.equal(networkIssue.category, "transient");
  assert.match(networkIssue.message, /^Upstream provider returned an error:/);

  const authExpired = classifyAgyApiError("Authentication expired. Please log back in.");
  assert.equal(authExpired.category, "auth");
  assert.match(authExpired.message, /agy login/);

  const modelUnavailable = classifyAgyApiError(
    "The requested model was not found, or your project does not have access to it.",
  );
  assert.equal(modelUnavailable.category, "model_unavailable");
  assert.match(modelUnavailable.message, /\/agy-models/);

  const terminated = classifyAgyApiError("Agent execution terminated due to error.");
  assert.equal(terminated.category, "fatal");
  assert.equal(terminated.message, "Antigravity agent execution stopped due to an error.");

  const tosUrl =
    "Your account is blocked due to a Terms of Service violation.\n\nSubmit an appeal: https://support.google.com/accounts/contact/suspended";
  assert.deepEqual(classifyAgyApiError(tosUrl), { category: "fatal", message: tosUrl });
});
