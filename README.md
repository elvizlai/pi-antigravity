# elvizlai/pi-antigravity

Clean 4-layer ACP [Pi](https://github.com/earendil-works/pi) provider extension powered directly by `agy acp` (`agy >= 1.5.28`).

Communicates over Antigravity CLI's public stdio JSON-RPC Agent Client Protocol (`agy acp --dangerously-skip-permissions`).

## Architecture

![Architecture](./docs/architecture.png)

- `src/acp/` — Shared type/abort helpers (`shared.ts`), process-group cleanup & detached one-shot CLI runner (`process-tree.ts`), binary verification (`agy >= 1.5.28`), ACP JSON-RPC 2.0 client transport (per-RPC abort/stall timeouts & 3-stage `stdin EOF -> SIGTERM -> SIGKILL` disposal), protocol event normalization, model discovery & config planning, `agy usage` quota fetching/formatting, and quota/stop-reason classification.
- `src/bridge/` — Localhost HTTP MCP server bridging Pi active tools & Pi-private skills (`pi__activate_skill`), `--agent` lifecycle helpers, and automatic `HINDSIGHT_DISABLE_HOOKS=1` propagation when Pi's Hindsight extension is active (preventing duplicate prompt injection and double session write-back).
- `src/provider/` — Extension settings (`~/.pi/agent/antigravity.json`), session-branch persistence, transcript prompt/system extraction (`getCurrentSystemMessage`), multimodal `read` inspection & inline continuation (`media.ts`, `splitToolResultMedia` / `buildToolMediaContinuationPrompt`), wave turn controller + replay store, runtime & first-response stall watchdog, Pi `streamSimple` adapter, and TUI card rendering.
- `index.ts` — Thin Pi extension entrypoint registering provider `"antigravity"` (with `refreshModels` & `streamSimple`), flags, display-only `antigravity` wrapper tool, commands, and session hooks.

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
| **Tools**            | `agy` built-in tools disabled (`"tools": []`); Pi active tools (`read`, `bash`, `edit`, `write`, `codemode`, `subagent`, MCP tools) + Pi-private skills (`pi__activate_skill`) are bridged via `--agent pi-tools-<pid>` and a loopback HTTP MCP server | `agy` executes its own built-in tools, skills, and workflows directly (`/swarm`, `/boost`, `/teamwork`, `/grill-me`, `/learn`, `/plan`, `run_workflow`) |
| **Execution & TUI**  | Tools execute inside Pi with Pi permissions, hooks, `<read-files>` tracking, and native Pi TUI cards                                                                                                                                                   | Tools and multi-agent pipelines execute inside `agy`; Pi displays a summary card                                                                        |
| **Multimodal files** | `pi__read` images, PDFs, audio, and video (`<= 20 MB` per file / `30 MB` total per prompt) are forwarded inline on a same-session `session/prompt` continuation                                                                                        | `agy`'s native `read_file` handles images, PDFs, audio, and video directly                                                                              |

- In `agy` mode, non-daemon background tasks and subagents stay alive within a single `session/prompt` turn until completion, while daemon tasks and interactive multi-turn `/swarm` workflows still benefit from a persistent Pi session (`interactive` TUI or `pi --mode rpc`); Pi's built-in `/compact` (and extension commands such as `/goal` if installed) take precedence locally before prompts reach `agy acp`.
- Choose the default tool mode with `--agy-tools pi` (default) or `--agy-tools agy`. The flag overrides `toolMode` in `~/.pi/agent/antigravity.json` (`"pi"` or `"native"`) for this run. Check the footer or `/agy-doctor` to see the active mode.
- When reopening a Pi session with a different or unrecorded tool mode, the extension starts a fresh ACP conversation seeded from Pi history instead of resuming or forking the previous agent. In Pi mode, a bridge failure stops the request rather than falling back to native agy tools.
- **Local media in `acp:pi`:** Only Pi's built-in, unpaged `read` can attach PDFs, audio or video. The extension checks file identity and Pi's preview, then drops the attachment if a hook changes or rejects the result. Without a preflight check (e.g. an extensionless PDF), the text must match the file bytes exactly. These checks aren't an atomic snapshot. Block the read before execution to prevent sharing.
- **External MCP in `acp:pi`:** Pi's hooks cover only calls through the bridge. Independently configured agy MCP servers can still run in agy 1.5.30, even with Pi's `--no-mcp --no-tools` and empty agent tool and server lists. Disable them in [agy's MCP settings](https://antigravity.google/docs/mcp/) if every call must go through Pi. This mode isn't a sandbox.
- **Long tool results:** agy may shorten live MCP output even when Pi displays it in full. Filter large logs at the source. Rebuilding an ACP conversation (e.g. after `/compact`) uses Pi's retained transcript, not agy's preview. Tool text and arguments are kept in full if the history and live prompt fit in 185,000 UTF-8 bytes. Otherwise the extension shortens tool entries and may omit older turns. Re-read images if needed; history only records their presence.
- **History edits in `acp:pi`:** Removing or rewriting earlier messages in a Pi `context` hook does not change what an existing agy conversation remembers. Do not rely on such edits for redaction. Filter sensitive content **before** it is sent. Use `/new` for a clean conversation, or `/agy-reset` while idle to start the next turn without replaying Pi history. Neither deletes previously sent data.
- In `acp:pi`, the bridge uses the tools Pi declares for each model request. When a tool such as `tool_search` changes that list, the bridge returns the completed tool results and resumes the ACP session with the updated tools, without waiting for another user message.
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
