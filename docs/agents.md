# Chat page and API: using Qwen4-35B-A3B on the Q8B from a browser or an AI agent

`moe/server/q4server.py` serves a web chat page and an OpenAI-compatible API on top of the q4e engine. Everything runs on the board;
nothing leaves the local network.

## Start the server

```bash
bash scripts/serve.sh          # this machine only: http://127.0.0.1:8080
bash scripts/serve.sh --lan    # the whole LAN, with an API key
```

- `--lan` listens on all interfaces and requires an API key. The key is created on first use in `~/.config/q4server/api-key`
  (mode 600) and is never printed by the script: `cat ~/.config/q4server/api-key` shows it.
- The script prints the board's LAN address, e.g. `http://192.168.1.50:8080` (chat page) and `http://192.168.1.50:8080/v1` (API base URL).
- Models: `MODEL=iq3_s` or `MODEL=iq2_xs` (default `q4_k_m`) and `LORA=pi` (the Pi LoRA adapter) choose the first model; the chat page's model
  button switches between the files in `models/` while the server runs (each switch restarts the engine, ~30-60 s; the API answers 503 meanwhile).
  The same from a script: `curl -X POST http://127.0.0.1:8080/admin/load -H 'Content-Type: application/json' -d '{"model": "iq3_s", "lora": "pi"}'`
  (plus the API key header in LAN mode); `GET /admin/models` lists what is on the board. Quality and speed per file: RESULTS.md "IQ3_S / IQ2_XS GGUFs".
- Loading takes about 35 s. The server then holds about 22.5 GiB of GPU memory and the board lock (`scripts/board-lock.sh`) until it stops.
- Stop it with Ctrl-C (or `kill <pid>` of `q4server.py`): the engine is shut down cleanly in both cases.
- Environment: `CTX` (context in tokens, default 16384, the size tested with MTP; up to 32768), `PORT` (8080), `EFFORT` (default
  reasoning effort `high`), `HEAP` (GPU heap in GiB, 24). Like every full-model run, the server leaves leaked GPU memory behind
  (see `scripts/gpu-run.sh`); after a few starts a reboot is needed.

## The chat page

Open the URL in any browser on the LAN. Features: streaming replies with a collapsible "thinking" panel, three reasoning levels
(Fast = off, Think = low, Deep = high), markdown with code highlighting and copy buttons, tables, stop and regenerate, conversation
list, light / dark theme, settings (system prompt, temperature, reply limit, API key), a live status pill (ready / generating /
busy with another client) and, per reply, prompt tokens, cached tokens, prefill time, tokens per second and MTP draft acceptance.
Conversations are stored in the browser (localStorage) only. The page has no external dependencies (works offline).

The **API & agents** button shows the base URL, model id, context size and ready-to-copy configurations for curl, Python, Hermes Agent,
Pi and opencode, filled in with the address the page was opened from.

## API

| | |
|---|---|
| Base URL | `http://<board>:8080/v1` |
| Model id | `qwen4-35b-a3b` |
| Auth | `Authorization: Bearer <key>` (only with `--lan` / `--api-key`) |
| Endpoints | `POST /v1/chat/completions` (stream or not), `GET /v1/models` (reports `context_length`), `GET /health` |

Supported: `messages` with `system` / `developer` / `user` / `assistant` / `tool` roles, text content (string or text parts), `tools` and
`tool_choice` (`none` disables tools), `tool_calls` in replies (`finish_reason: "tool_calls"`), `reasoning_content` in replies and in history,
`reasoning_effort` (`off`/`none`, `low`/`minimal`, `high`/`medium`, `xhigh`) or `chat_template_kwargs.enable_thinking: false`, `temperature`
(0 = greedy), `top_k`, `top_p`, `seed`, `max_tokens` / `max_completion_tokens`, `stop`, `stream_options.include_usage`. Replies carry `usage`
(with `prompt_tokens_details.cached_tokens`) and `timings` (prefill / generate seconds, MTP drafts).

Not supported: images and audio, `n > 1`, logprobs, the Responses API (`/v1/responses`) and the Anthropic Messages API.

Behaviour worth knowing:
- One model, one request at a time; further requests wait their turn.
- **Prompt reuse.** A request that continues the previous conversation, or shares its system prompt, only processes the new tokens. Agents
  send a long system prompt with tool definitions (several thousand tokens); the first request pays for it once (prefill runs at
  about 60-75 tokens/s, so 8000 tokens take about 2 minutes), later requests reuse it.
- Speed: about 14 tokens/s plain, 15-17 with MTP speculation (exact: the output is the same as without it).

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello!"}], "reasoning_effort": "off"}'
```
With `--lan`, add `-H "Authorization: Bearer $Q4_API_KEY"` after `export Q4_API_KEY=$(cat ~/.config/q4server/api-key)`.

## Agents

Replace `192.168.1.50` with the board's address. With a key, export it as `Q4_API_KEY` on the agent's machine.

### Hermes Agent (`~/.hermes/config.yaml`, or `hermes model` → "Custom endpoint")

```yaml
model:
  provider: custom
  base_url: http://192.168.1.50:8080/v1
  default: qwen4-35b-a3b
  key_env: Q4_API_KEY          # omit for a local server without a key
  context_length: 65536        # Hermes' minimum; see below

compression:
  enabled: true
  threshold_tokens: 11000      # about 0.7 x the server's real context (16384); 22000 for CTX=32768
```

Hermes refuses context windows below 64,000 tokens at startup, and this engine serves at most 32,768. The pinned `context_length` passes
that check; `compression.threshold_tokens` makes Hermes summarise the conversation before it outgrows the real window. Keep the value
below the server's context (shown by `GET /v1/models` and in the page's API panel). If a request is still too long, the server answers
400 `context_length_exceeded`.

### Pi (`~/.pi/agent/models.json`)

```json
{
  "providers": {
    "q8b": {
      "baseUrl": "http://192.168.1.50:8080/v1",
      "api": "openai-completions",
      "apiKey": "$Q4_API_KEY",
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4-35B-A3B (Radxa Q8B)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 16384,
          "maxTokens": 8192,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "compat": { "supportsDeveloperRole": true, "supportsReasoningEffort": true, "maxTokensField": "max_tokens" }
        }
      ]
    }
  }
}
```
Then `pi --model q8b/qwen4-35b-a3b`, or `/model` inside pi. Without a key use `"apiKey": "none"`.

### opencode (`opencode.json` in a project, or `~/.config/opencode/opencode.json`)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "q8b/qwen4-35b-a3b",
  "provider": {
    "q8b": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Radxa Q8B",
      "options": { "baseURL": "http://192.168.1.50:8080/v1", "apiKey": "{env:Q4_API_KEY}" },
      "models": {
        "qwen4-35b-a3b": { "name": "Qwen4-35B-A3B", "reasoning": true, "tool_call": true, "limit": { "context": 16384, "output": 8192 } }
      }
    }
  }
}
```
This is the `provider` / `npm` / `options` form, which all opencode versions read (newer versions also accept `providers` with `package`
/ `settings`). Pick the model with `/models`.

### Anything else

Any client with an "OpenAI-compatible" provider works the same way (Open WebUI, Cherry Studio, Continue, LibreChat, the OpenAI SDKs in
Python / JavaScript / Go, LangChain `ChatOpenAI(base_url=...)`): base URL `http://<board>:8080/v1`, model `qwen4-35b-a3b`, the key or any
placeholder string.

```python
from openai import OpenAI
client = OpenAI(base_url="http://192.168.1.50:8080/v1", api_key="<key or 'none'>")
r = client.chat.completions.create(model="qwen4-35b-a3b", messages=[{"role": "user", "content": "Hi"}],
                                   extra_body={"reasoning_effort": "off"})
print(r.choices[0].message.content)
```

## Tested (2026-12-09, full model, 16k context, MTP on; clocks not pinned)
Chat page in a browser (Fast and Think replies, stop in the middle of a reply, regenerate, API panel); `curl` non-streaming and streaming;
a streamed tool call (`get_weather` → `{"city": "Berlin"}`, `finish_reason: "tool_calls"`), repeated with 0.08 s prefill thanks to prompt
reuse; API key enforcement (page without a key, API 401 without / with a wrong key, 200 with the right one). Replies ran at 14.6-17.2 tokens/s.
The agent configurations follow each project's documentation (December 2026) and were not run against the agents themselves here.
