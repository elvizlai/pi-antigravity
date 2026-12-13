# elvizlai/pi-antigravity

A [Pi](https://github.com/earendil-works/pi) provider powered by Antigravity CLI (`agy >= 1.5.28`). Both tool modes send model requests to `agy acp --dangerously-skip-permissions` over the public Agent Client Protocol (ACP).

## Architecture

![Pi and agy exchange prompts and events over ACP. In acp:pi, Pi runs bridged tools. In acp:agy, agy runs native tools and Pi displays the results.](./docs/architecture.png)

The provider uses two separate channels: ACP for inference and MCP for bridged tool calls. The four layers are:

- `index.ts` registers the `antigravity` provider, commands, flags, session hooks and display-only wrapper tool.
- `src/provider/` implements Pi's `streamSimple`, tracks settings and branch state, and coordinates streaming, tool results, media attachments and TUI replay.
- `src/acp/` manages `agy` processes, carries JSON-RPC requests and events over stdio, and queries the CLI for models and quota. Worker shutdown escalates from closing stdin to `SIGTERM` and then `SIGKILL` if needed.
- `src/bridge/` exposes Pi tools and private skills over loopback HTTP MCP. It also manages temporary `--agent` definitions and sets `HINDSIGHT_DISABLE_HOOKS=1` by default when Pi already runs Hindsight.

**Main conversation.** Background warmup initializes the worker and calls `session/list` without opening a conversation. At request time the provider uses the current Pi branch to reuse or resume a session, fork at a recorded message ID, or start a new session with retained Pi history when needed.

**Isolated requests.** Pi's compaction summaries and auxiliary tasks run on separate workers. Each task starts a fresh ACP session, even when reusing an idle worker. Tasks that need tools get a dedicated MCP bridge.

## Requirements

- Node.js `>= 22.18.0`
- Pi `>= 1.9.0`
- Antigravity CLI (`agy`) `>= 1.5.28`

## Installation

Add the package to `~/.pi/agent/settings.json`, then restart Pi or run `/reload`:

```json
{
  "packages": ["git:github.com/elvizlai/pi-antigravity"]
}
```

## Tool Modes & Settings

Extension settings are stored independently in `~/.pi/agent/antigravity.json` (never modifying Pi's `settings.json`):

| Aspect               | `pi` (`acp:pi`, default)                                                                                                                                                                                                                               | `agy` (`acp:agy`)                                                                                                                                       |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Tools**            | `--agent pi-tools-<pid>-<uuid>` disables `agy` built-in tools (`"tools": []`). A loopback HTTP MCP server exposes Pi's active tools (`read`, `bash`, `edit`, `write`, `codemode`, `subagent`, MCP tools) and Pi-private skills (`pi__activate_skill`). | `agy` executes its own built-in tools, skills, and workflows directly (`/swarm`, `/boost`, `/teamwork`, `/grill-me`, `/learn`, `/plan`, `run_workflow`) |
| **Execution & TUI**  | Tools execute inside Pi with Pi permissions, hooks, `<read-files>` tracking, and native Pi TUI cards                                                                                                                                                   | Tools and multi-agent pipelines execute inside `agy`; Pi displays a summary card                                                                        |
| **Multimodal files** | `pi__read` images, PDFs, audio, and video (`<= 20 MB` per file / `30 MB` total per prompt) are forwarded inline on a same-session `session/prompt` continuation                                                                                        | `agy`'s native `read_file` handles images, PDFs, audio, and video directly                                                                              |

- In `agy` mode, non-daemon background tasks and subagents stay alive within a single `session/prompt` turn until completion, while daemon tasks and interactive multi-turn `/swarm` workflows still benefit from a persistent Pi session (`interactive` TUI or `pi --mode rpc`); Pi's built-in `/compact` (and extension commands such as `/goal` if installed) take precedence locally before prompts reach `agy acp`.
- Choose the default tool mode with `--agy-tools pi` (default) or `--agy-tools agy`. The flag overrides `toolMode` in `~/.pi/agent/antigravity.json` (`"pi"` or `"native"`) for this run. Check the footer or `/agy-doctor` to see the active mode.
- When reopening a Pi session with a different or unrecorded tool mode, the extension starts a fresh ACP conversation seeded from Pi history instead of resuming or forking the previous agent. In Pi mode, a bridge failure stops the request rather than falling back to native agy tools.
- **Local media in `acp:pi`:** Only Pi's built-in, unpaged `read` can attach PDFs, audio or video. The extension checks file identity and Pi's preview, then drops the attachment if a hook changes or rejects the result. Without a preflight check (e.g. an extensionless PDF), the text must match the file bytes exactly. These checks aren't an atomic snapshot. Block the read before execution to prevent sharing.
- **External MCP in `acp:pi`:** Pi's hooks cover only calls through the bridge. Independently configured agy MCP servers can still run in agy 1.5.30, even with Pi's `--no-mcp --no-tools` and empty agent tool and server lists. Disable them in [agy's MCP settings](https://antigravity.google/docs/mcp/) if every call must go through Pi. This mode isn't a sandbox.
- **Long tool results:** agy may shorten live MCP output even when Pi displays it in full. Filter large logs at the source. Rebuilding an ACP conversation (e.g. after `/compact`) uses Pi's retained transcript, not agy's preview. Tool text and arguments are kept in full if the history and live prompt fit in 185,000 UTF-8 bytes. Otherwise the extension shortens tool entries and may omit older turns. Re-read images if needed; history only records their presence.
- **History edits in `acp:pi`:** Removing or rewriting earlier messages in a Pi `context` hook does not change what an existing agy conversation remembers. Do not rely on such edits for redaction. Filter sensitive content **before** it is sent. Use `/new` for a clean conversation, or `/agy-reset` while idle to start the next turn without replaying Pi history. Neither deletes previously sent data.
- In `acp:pi`, the provider checks Pi's tools, system instructions, model, thinking level and plan mode on every model request, including after tool calls. If a tool such as `tool_search` changes the catalog, the bridge returns the completed results and the provider resumes the ACP session with the new tools, without waiting for another user message.
- In `acp:pi`, Pi's custom system prompt and tool guidelines are appended to agy's instructions. Pi's `--no-context-files` stops Pi from forwarding project files, but does **not** disable [agy's independent workspace rule discovery](https://antigravity.google/docs/customization-discovery/) (including `AGENTS.md` and `GEMINI.md`).
- `agy >= 1.5.28` natively discovers both user-global `~/.agents/skills` and workspace `.agents/skills` in `acp:agy` and `acp:pi` modes, while Pi-private skills (`~/.pi/agent` and `.pi`) are bridged via `pi__activate_skill` in `acp:pi`.

## Timeouts & Failure Handling

- **First-event watchdog (`120s` default)**: covers both handshake/session setup (`initialize`, `newSession` / `resumeSession` / `forkSession`, `setConfigOption`) and pre-first-event `session/prompt`, clearing immediately once any thinking, text, or tool/subagent activity begins — so subagents and long-running tasks have no time limit. If `agy acp` stalls for 120 seconds before emitting an initial event, the runtime cancels and disposes the stalled worker cleanly.
- **Session recovery & per-turn fork**: `-32002` (`Session not found`) automatically reopens/resumes the ACP session on the live ACP server, and Pi `/clone`, `/fork`, and `/tree` rewinds use ACP per-turn `session/fork` (`_meta.jetbrains.air.fork.messageId`) without replaying history (falling back seamlessly to seeded `session/new` on markers without `lastMessageId`, compacted branches, or `-32602`/`-32002` fork rejections).
- **Explicit quota & terminal stop reasons**: quota exhaustion (`Antigravity quota exceeded`), `max_turn_requests`, and `refusal` fail fast without retries.

## Commands & Flags

- `/agy-tools [pi|agy]` — Show the current mode at any time, or change it in an idle session before the first message. This choice is temporary: `/new` restores the startup default. Rewinding the tree or running `/agy-reset` does not unlock a session with messages.
- `/agy-plan [on|off]` — Toggle ACP `plan` execution mode vs `default`
- `/agy-reset` — Reset the bound ACP conversation while Pi is idle and start fresh on the next turn
- `/agy-doctor` — Verify `agy >= 1.5.28`, auth status, bridge server state, ACP connection, and quota status
- `/agy-models` — Refresh available models from `agy models`
- `/agy-usage` — Show Antigravity 5-hour and weekly model quotas (progress bars & reset times)

CLI flags: `--agy-tools pi|agy`, `--agy-plan`, `--agy-sandbox`, `--agy-add-dir dir1,dir2`.

## Development

```bash
npm install
npm run check
npm test
```

To update the diagram, edit [`docs/architecture.svg`](./docs/architecture.svg) and export it at its native size (2688 × 1512) to `docs/architecture.png`.
