# CodeGollm

Current version: `0.6.0`

`codegollm` is a minimal Go/Bubble Tea coding TUI. It supports OpenAI API-key auth, ChatGPT OAuth via the ChatGPT/Codex Responses backend, and local Ollama models.

## Install

### From source

With Go 1.27.4 or newer installed:

```sh
go install github.com/merefield/codegollm@latest
```

Go puts the binary in `GOBIN` or, if that is unset, in `GOPATH/bin`. Add that directory to `PATH` to run `codegollm` from any workspace.

### Prebuilt binaries

Published releases provide standalone binaries for Linux, macOS 13 or newer, and Windows on AMD64 and ARM64. The installers verify the archive’s SHA-256 checksum and the binary’s version. [GitHub Releases](https://github.com/merefield/codegollm/releases)

On Linux or macOS:

```sh
curl -fsSL https://raw.githubusercontent.com/merefield/codegollm/master/install-release.sh | sh
```

The installer defaults to `$HOME/.local/bin`. Add that directory to `PATH` or set `CODEGOLLM_BIN_DIR` to a writable directory already on `PATH`. To select a release, set `CODEGOLLM_VERSION=vX.Y.Z` on the installer command or pass `--version vX.Y.Z` to the downloaded script.

On Windows, run the following in PowerShell:

```powershell
$installer = Join-Path ([IO.Path]::GetTempPath()) ("install-codegollm-" + [guid]::NewGuid() + ".ps1")
Invoke-WebRequest -UseBasicParsing -ErrorAction Stop https://raw.githubusercontent.com/merefield/codegollm/master/install-release.ps1 -OutFile $installer
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $installer
Remove-Item $installer
```

The policy setting applies to the installer process. The default destination is `%LOCALAPPDATA%\Programs\codegollm\bin`. Add it to your user `PATH` or use `-BinDir` to choose a directory already on `PATH`. Use `-Version vX.Y.Z` to select a release.

Verify an installation with `codegollm --version`. The [release workflow](.github/workflows/release.yml) publishes the archives and checksums when a version tag matching the binary version is pushed from `master`.

## Tools and controls

It exposes four model tools:

- `read`
- `write`
- `edit`
- `bash`

File tools require paths relative to the workspace and reject `..` paths that would leave it. They follow symbolic links using your normal filesystem permissions. Reads run automatically. Approval prompts show the diff for writes and edits, and the command and timeout for Bash. Bash starts in the workspace and runs with your user permissions.

The `read` tool also handles basic `rg`-style inspection. `{"path":"src","pattern":"TODO"}` finds lines containing literal, case-sensitive text and returns `path:line:text` matches. `{"path":".","list_files":true}` lists workspace files recursively. Both operations run without prompting, stay inside the workspace, skip hidden entries and symlinks encountered during traversal, and return up to 100 results. Text search skips binary files and files larger than 1 MiB. Workspace searches may include visible files listed in `.gitignore`.

Prompt controls:

- `Enter`: send the current prompt.
- `Up` / `Down`: navigate prompts sent during the current run.
- `Ctrl+U`: clear the current prompt.
- `Esc`: interrupt active work and pause a running goal.
- `Ctrl+C`: quit. In the model picker, it closes the picker.

While a model call, tool run, model list, or login flow is active, the `working...` indicator animates.

Assistant replies render basic Markdown in the terminal, including headings, emphasis, lists, quotes, links, and code blocks. The session stores the original Markdown text.

Approval controls:

- `y` or `Enter`: approve once.
- `a`: always approve this exact operation and save that approval in `config.yaml`.
- `n` or `Esc`: deny and type revised instructions for what codegollm should do differently.

Slash commands:

- `/auth` shows the active profile, configured profiles, and the auth store path.
- `/login openai-api-key [profile] [env]` uses an OpenAI API key from an environment variable.
- `/login openai-chatgpt [profile] [workspace_id]` logs in with a ChatGPT account and stores a local auth profile.
- `/logout [profile]` removes an auth profile.
- `/model` opens a curated, scrollable model picker. Select a model with `Enter` to save it. OpenAI API-key providers query `/models` under `openai_base_url` and filter for coding models. ChatGPT OAuth uses the live ChatGPT Codex catalog. Ollama tries `ollama list` first and falls back to its `/api/tags` endpoint.
- `/model all` lists all eligible models from the same discovery source.
- `/model auto` saves `model: auto`, so OpenAI and ChatGPT requests choose from the current provider catalog using `preferred_models`.
- `/reasoning [none|minimal|low|medium|high|xhigh]` shows or saves the OpenAI reasoning level.
- `/fast [on|off|toggle]` toggles fast model preference for automatic model selection.
- `/goal 30m <objective>` starts an autonomous goal with a time budget.
- `/goal status` shows the current goal, its status, and the time remaining.
- `/goal stop` interrupts the active goal and saves the remaining time.
- `/goal resume` continues a stopped or blocked goal using its remaining time.
- `/help` lists available commands.

## Requirements

- Go 1.27.4 or newer to build from source
- `bash` on `PATH` to run shell commands, including on Windows
- For hosted models, an OpenAI API key in your shell environment or a ChatGPT login through `/login openai-chatgpt`
- A tool-capable model. The built-in default is `gpt-4.1-mini`, and the shipped [example config](config.yaml) selects `gpt-5.4-mini`.

```bash
export OPENAI_API_KEY=sk-...
```

You can also put it in a `.env` file in the workspace or alongside the `config.yaml` that CodeGollm loads. Existing environment variables take precedence, followed by the workspace `.env` and then the config directory’s `.env`.

```bash
OPENAI_API_KEY=sk-...
```

Keep the API key in the environment. The default profile reads `OPENAI_API_KEY`. To use a different variable, register a profile with `/login openai-api-key [profile] [env]`. This excerpt follows the shipped example.

```yaml
provider: openai
model: gpt-5.4-mini
auth_profile: openai-api-key:default
preferred_models:
  - gpt-5.5
  - gpt-5.4
  - gpt-5.4-mini
  - gpt-5.2-codex
  - gpt-5.1-codex
  - gpt-5-codex
  - gpt-5
  - gpt-4.1
  - gpt-4.1-mini
reasoning_level: medium
include_reasoning_in_context: true
fast: false
openai_base_url: https://api.openai.com/v1
openai_api_key_env: OPENAI_API_KEY
context_budget_tokens: 32000
bash_timeout: 2m
bash_max_timeout: 30m
```

Providers:

| Provider | Auth | Endpoint style |
| --- | --- | --- |
| `openai` | OpenAI API key | Responses API at `{openai_base_url}/responses` |
| `openai-compat` | OpenAI-compatible API key | Chat Completions at `{openai_base_url}/chat/completions` |
| `openai-chatgpt` | ChatGPT OAuth | ChatGPT/Codex Responses backend at `{chatgpt_codex_base_url}/responses` |
| `ollama` | none | Ollama chat API at `{ollama_url}/api/chat` |

`openai` and `openai-chatgpt` use the same Responses request/response shape for messages, tools, and reasoning; they differ by authentication and base endpoint.

Keep real `.env` files uncommitted.

Run `/login openai-chatgpt` inside the TUI to sign in with a ChatGPT account. CodeGollm opens the browser for OAuth and stores credentials in `codegollm/auth-profiles.json` under your OS user config directory, with file mode `0600` on Unix. Use `/auth` to see the actual path and active profile. The YAML selects the provider, profile, and optional ChatGPT workspace.

```yaml
provider: openai-chatgpt
auth_profile: openai-chatgpt:default
chatgpt_workspace_id: org-...
```

After login, use `/model` to pick an available model or `/model auto` to enable automatic selection. CodeGollm uses the ChatGPT Codex Responses backend with the OAuth access token when the login reports `using ChatGPT Responses backend`. If the optional API-key exchange succeeds, the profile uses the Chat Completions endpoint under `openai_base_url` with that key.

For Ollama, change the provider, model, and local Ollama URL:

```yaml
provider: ollama
model: gemma4:latest
ollama_url: http://localhost:11434
```

Ollama does not use an auth profile or API key. `reasoning_level` controls whether CodeGollm sends Ollama `think: true`: any value other than blank or `none` enables it. Set `include_reasoning_in_context: true` to display Ollama `message.thinking` as an assistant message before the answer and keep it in future context:

```yaml
provider: ollama
model: gemma4:latest
ollama_url: http://localhost:11434
reasoning_level: medium
include_reasoning_in_context: true
```

## Run

Start CodeGollm in the workspace you want it to use:

```bash
codegollm
```

From a source checkout, use `go run .` or build a local binary:

```bash
go build -o codegollm .
```

Copy the [example config](config.yaml) into your workspace and edit it to change the model, Ollama URL, or system prompt. Shell flags can override runtime behaviour without saving config:

```bash
codegollm --reasoning high --fast
codegollm --reasoning low --no-fast
```

Set `model: auto` to choose from the current catalog at request time, prioritizing available entries from `preferred_models`. With ChatGPT OAuth, if no preference matches and `fast: true`, CodeGollm looks for a `nano` or `mini` model before falling back to the backend’s first selectable model. If discovery is unavailable, set an explicit `model` in `config.yaml` to continue with that model. The `/model` picker also uses `preferred_models` to mark and order the recommended OpenAI/ChatGPT choice.

`reasoning_level` is sent as Responses `reasoning.effort` for `openai` and `openai-chatgpt`, and as Chat Completions `reasoning_effort` for `openai-compat`. It is omitted for non-reasoning models such as GPT-4.1. ChatGPT OAuth uses the live catalog’s supported reasoning levels when available, including for explicitly selected models. For Ollama, any non-empty value other than `none` sends `think: true`. Unsupported `xhigh` requests are downgraded to `high` where supported. For catalog-listed ChatGPT models, other unsupported levels use the model’s default. Set `include_reasoning_in_context: true` to show returned Ollama thinking or OpenAI-style reasoning summaries as an assistant message before the assistant response and keep that message in future context. `fast: true` biases automatic model selection toward `mini` or `nano` models rather than sending provider-specific latency controls that may not be available on every account.

`context_budget_tokens` defaults to `32000`. It is an estimated input-token threshold covering instructions, tool definitions, and conversation history. Set it below your model's context window to leave space for its reply. When estimated input exceeds the threshold, including during a tool loop, CodeGollm folds newly eligible history into a running summary. The original and latest user requests stay verbatim, and a tool call stays with its results. The session file retains the stored transcript, including history covered by a summary. Tool results retain the existing 1 MiB output cap.

If a summary fails, CodeGollm reports the failure and keeps the unprocessed history. After a provider reports a context-window error, CodeGollm retries the request only if it can first compact the history successfully. Existing session summaries load automatically. The former `recent_history_messages` setting is ignored.

`approved_tools` stores exact approved operations. Write and edit approvals include the exact target path and proposed content/change. Bash approvals match the exact command string. A timeout above either the configured default or the old two-minute limit requires a separate approval for that command and duration.

`bash_timeout` defaults to `2m` and `bash_max_timeout` defaults to `30m`. Bash calls may request a timeout using a duration string such as `{"command":"go test ./...","timeout":"5m"}`. The requested duration must be positive and at most the configured maximum. The approval prompt shows the timeout. The goal deadline can end a command sooner, and `Esc` cancels an active command. On Unix, timeouts and cancellation terminate the command's process group.

Each workspace gets a resumable session file at `.codegollm/session.json`. On startup, `codegollm` loads that file if present and resumes the previous conversation summary and message history.

In goal mode, CodeGollm continues after intermediate replies until the model reports completion or a blocker, the budget expires, or you stop it. Use a positive duration with units such as `45s`, `30m`, or `1h30m`. The budget includes time spent waiting for approval, and existing approval rules apply. You can enter `/goal status` and `/goal stop` while work is running or an approval is pending. The goal state is saved with the conversation. Use `/goal resume` to continue a stopped or blocked goal after reopening the workspace. An expired goal needs a new budget.

When launched from another directory, `codegollm` uses that directory as the workspace root. It loads `config.yaml` from the current directory if present, otherwise from the directory containing the `codegollm` binary.

The [duplication ratchet](tools/duplication/README.md) documents how to reproduce the CI scan and how successful `master` builds tighten the production Go duplication limits.

## Size comparison

| Agent | Release | Source lines | Download | Unpacked |
| --- | --- | ---: | ---: | ---: |
| [CodeGollm](https://github.com/merefield/codegollm) | [v0.5.2](https://github.com/merefield/codegollm/releases/tag/v0.5.2) | 4,458 | 4.0 MiB | 9.8 MiB |
| [Aider](https://github.com/Aider-AI/aider) | [v0.86.0 wheel](https://pypi.org/project/aider-chat/0.86.0/#files) | 14,148 | 0.36 MiB | 1.16 MiB |
| [Pi Coding Agent](https://github.com/earendil-works/pi) | [v1.7.0](https://github.com/earendil-works/pi/releases/tag/v1.7.0) | 117,186 | 56.3 MiB | 125.0 MiB |
| [OpenCode](https://github.com/anomalyco/opencode) | [v1.19.6](https://github.com/anomalyco/opencode/releases/tag/v1.19.6) | 177,829 | 76.2 MiB | 205.8 MiB |
| [Gemini CLI](https://github.com/google-gemini/gemini-cli) | [v0.71.1 bundle](https://github.com/google-gemini/gemini-cli/releases/tag/v0.71.1) | 216,301 | 24.2 MiB | 116.2 MiB |
| [Goose](https://github.com/aaif-goose/goose) | [v1.61.1](https://github.com/aaif-goose/goose/releases/tag/v1.61.1) | 236,022 | 60.7 MiB | 204.2 MiB |
| [Codex CLI](https://github.com/openai/codex) | [v0.172.0](https://github.com/openai/codex/releases/tag/rust-v0.172.0) | 1,063,103 | 119.6 MiB | 306.4 MiB |

**Source counts.** `cloc` counts nonblank, noncomment lines at each release tag. Pi, OpenCode, and Gemini CLI include their CLI and local runtime packages. Aider covers its Python package, Goose its Rust crates, and Codex the `codex-rs` workspace. Separate test files, vendored code, and generated files identified by name or directory are excluded. Inline Rust tests are included. CodeGollm v0.5.2 has 6,591 Go lines including tests, and Pi has 65,142 lines in its coding-agent package alone.

**Release packages.** Sizes are for Linux x86-64 artifacts where available. Aider’s wheel requires Python and separately installed dependencies, and the Gemini CLI bundle uses Node.js. The Codex row measures the single CLI binary. Its standard installer downloads the package with helper binaries, which is 191.1 MiB compressed and 503.2 MiB unpacked. [Codex installer source](https://github.com/openai/codex/blob/rust-v0.172.0/scripts/install/install.sh)

## Disclaimer

The `openai-chatgpt` provider offers best-effort compatibility with the ChatGPT Codex backend and is subject to your account’s access and limits. OpenAI’s terms prohibit circumventing limits or safeguards. [OpenAI Terms of Use](https://openai.com/policies/terms-of-use/) · [OpenAI Services Agreement](https://openai.com/policies/services-agreement/)

## License

CodeGollm is licensed under the GNU General Public License, version 2. [License](LICENSE.txt) · [Copyright notice](COPYRIGHT.txt)

The release installer scripts are licensed under the MIT License. [Installer license](LICENSE.installers)
