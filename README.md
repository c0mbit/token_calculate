# token_calculate

**Local Flight Computer & FinOps Control Proxy for LLM Agents and Reasoning Models**

`token_calculate` is a localhost-only (`127.0.0.1:8787`) observability, cost-control, and circuit-breaker proxy for AI coding agents and reasoning models. It intercepts OpenAI, Anthropic, and Google Gemini requests (including SSE streams), simulates token costs before dispatch, compresses redundant tool/context payloads on the fly, detects runaway reasoning or identical tool-call loops, and exports verifiable session receipts in JSON and Markdown.

---

## Key Capabilities

- **Pre-Flight Dry-Run Simulator (`POST /api/dry-run`)**
  - Exact local input token counting broken down by `system_prompt`, `conversation_history`, `tool_schemas`, `attached_files`, and `other` with percentages.
  - Historical quantile corridor (`min` / `expected` p50 / `high` p90) for reasoning tokens, output tokens, and USD cost (with deterministic cold-start heuristics).
  - **What-If Model Matrix**: side-by-side comparison across 4+ models (`fits_context`, context window utilization %, remaining headroom, and projected cost).
- **On-the-Fly Smart Compressor (`off` / `safe-minify` / `aggressive`)**
  - `safe-minify`: minifies verbose JSON inside tool/function responses (OpenAI `tool`, Anthropic `tool_result`, Gemini `functionResponse`) and normalizes redundant whitespace without altering semantics.
  - `aggressive`: compacts older conversation turns (preserving the system prompt and the latest 4 turns) while extracting and preserving critical file paths, terminal exit codes, error traces, and key decisions.
  - Tracks **Saved by Compressor** (tokens and USD) per step and across the entire session without mutating caller objects.
- **Runaway Loop & Reasoning Circuit Breaker (`warn` / `block`)**
  - Detects consecutive identical tool calls via canonicalized argument hashing (`SHA-256`), reasoning token caps, and session USD budget exhaustion.
  - Computes the **Water Index** (`Thinking-to-Output Ratio`) and emits actionable recommendations to lower `reasoning_effort` or switch models.
  - In `block` mode, rejects over-budget requests pre-flight (`HTTP 429`) or cleanly aborts active SSE streams mid-flight (`event: token_calculate_circuit_breaker` + `data: [DONE]`) without corrupting SSE framing.
- **Post-Response Accounting & Human-Readable Limits**
  - Exact split (`input`, `reasoning`, `output`, `total`, `cost_usd`, `remaining_budget_usd`), context-window threshold alerts at **70% (`warning`)** and **80% (`critical`)**, and estimated `~N remaining requests`.
- **Zero-Telemetry Privacy & Local Persistence**
  - Bound strictly to `127.0.0.1`. API keys pass transiently from client headers or local environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) and are never written to SQLite, receipts, or logs.
  - Optional **Privacy Mode** stores only metrics, timestamps, and `SHA-256` hashes with zero prompt or response text on disk.

---

## Architecture

```text
  Agent / SDK Client (OpenAI, Anthropic, Gemini)
          │
          ▼  http://127.0.0.1:8787  (X-TC-Session, X-TC-Compression, X-TC-CB-Action)
┌──────────────────────────────────────────────────────────────────────┐
│ FastAPI Proxy & Control Plane (src/token_calculate/api.py)           │
│                                                                      │
│  [1] Pre-Flight Budget Guard & Smart Compressor (compressor.py)      │
│  [2] Local Tokenizer & Component Breakdown (tokenizer.py)            │
│  [3] Upstream Streaming/JSON Proxy (OpenAI / Anthropic / Gemini)     │
│  [4] Live SSE Circuit Breaker & Water Index (circuit_breaker.py)     │
│  [5] SQLite WAL Store w/ Privacy Mode (storage.py) + SSE Event Bus   │
└──────────────────────────────────────────────────────────────────────┘
          │                                  │
          ▼                                  ▼
   Upstream LLM API                  Dark Web Dashboard (/)
   (HTTPS / SSE)                     & JSON/Markdown Receipts
```

---

## Quickstart

### 1. Install & Run

```powershell
uv venv
uv pip install -e ".[dev]"
.venv\Scripts\python.exe -m token_calculate.cli serve --host 127.0.0.1 --port 8787
```

Open the local web dashboard at `http://127.0.0.1:8787/`.

### 2. Route Agent Traffic Through the Proxy

| Provider | Proxy Endpoint | Upstream Key Header / Env |
| --- | --- | --- |
| **OpenAI / Compatible** | `POST http://127.0.0.1:8787/v1/chat/completions`<br>`POST http://127.0.0.1:8787/v1/responses` | `Authorization: Bearer ...` or `OPENAI_API_KEY` |
| **Anthropic Messages** | `POST http://127.0.0.1:8787/v1/messages` | `x-api-key` or `ANTHROPIC_API_KEY` |
| **Google Gemini** | `POST http://127.0.0.1:8787/v1beta/models/{model}:generateContent`<br>`POST http://127.0.0.1:8787/v1beta/models/{model}:streamGenerateContent` | `x-goog-api-key` or `GEMINI_API_KEY` |

Optional per-request control headers:
- `X-TC-Session`: logical session ID (default: `default`)
- `X-TC-Compression`: `off` | `safe-minify` | `aggressive`
- `X-TC-CB-Action`: `warn` | `block`

Every non-streaming response includes `X-TC-*` telemetry headers (`X-TC-Input-Tokens`, `X-TC-Reasoning-Tokens`, `X-TC-Output-Tokens`, `X-TC-Cost-Usd`, `X-TC-Saved-Tokens`, `X-TC-Remaining-Budget-Usd`, `X-TC-Est-Remaining-Requests`, `X-TC-Context-Alert`, `X-TC-Water-Ratio`, `X-TC-CB-Triggered`). Streaming responses include pre-flight `X-TC-*` headers and publish post-stream totals to `/api/events`, `/api/sessions/{id}/summary`, and exported receipts.

---

## CLI Commands

```powershell
.venv\Scripts\python.exe -m token_calculate.cli --help
.venv\Scripts\python.exe -m token_calculate.cli serve --host 127.0.0.1 --port 8787
.venv\Scripts\python.exe -m token_calculate.cli models
.venv\Scripts\python.exe -m token_calculate.cli dry-run --file payload.json --provider openai --model o3-mini
.venv\Scripts\python.exe -m token_calculate.cli status --session default
.venv\Scripts\python.exe -m token_calculate.cli receipt --session default --format markdown --out receipt.md
```

---

## Local Pricing Catalog & Tokenizer Calibration

Model context windows and per-million token rates live in `pricing_catalog.json` and can be edited directly or updated at runtime via `PUT /api/pricing`:

| Model ID | Provider | Context Window | Input / 1M | Output / 1M | Reasoning / 1M |
| --- | --- | ---: | ---: | ---: | ---: |
| `o3-mini` | `openai` | 200,000 | $1.10 | $4.40 | $4.40 |
| `gpt-4o` | `openai` | 128,000 | $2.50 | $10.00 | $10.00 |
| `gpt-4o-mini` | `openai` | 128,000 | $0.15 | $0.60 | $0.60 |
| `claude-sonnet-4-5` | `anthropic` | 200,000 | $3.00 | $15.00 | $15.00 |
| `claude-3-5-haiku` | `anthropic` | 200,000 | $0.80 | $4.00 | $4.00 |
| `gemini-2.5-pro` | `gemini` | 1,048,576 | $1.25 | $10.00 | $10.00 |
| `gemini-3.1-flash-lite` | `gemini` | 1,048,576 | $0.10 | $0.40 | $0.40 |
| `gemini-2.5-flash` | `gemini` | 1,048,576 | $0.15 | $0.60 | $3.50 |
| `deepseek-reasoner` | `openai` | 128,000 | $0.55 | $2.19 | $2.19 |

### Local Tokenizer Calibration

- **OpenAI (`tiktoken_o200k` / `tiktoken_cl100k`)**: exact local BPE encoding via `tiktoken` (zero network calls once cached, with deterministic local heuristic fallback).
- **Gemini (`gemini_calibrated`)**: calibrated empirically against live Gemini API `usageMetadata.promptTokenCount` across 7 diverse fixtures (prose, Python code, Cyrillic agent prompts, JSON tool schemas, multi-turn function calls, numeric logs, and minimal pings) — achieving **3.24% Mean Absolute Percentage Error (MAPE)** by extracting Gemini `parts[].text` directly and compensating for SentencePiece single-digit tokenization.
- **Anthropic (`anthropic_calibrated`)**: calibrated `cl100k_base` baseline with a `1.08x` density factor across code, JSON schemas, and multilingual prompts (+8.1% to +11.1% over raw `cl100k_base`).

---

## Before / After: Compressor & Circuit Breaker

### Scenario: Multi-Turn Coding Agent with Verbose Tool Output & Runaway Thinking

1. **Before `token_calculate` (`off` / unguarded):**
   - Agent sends pretty-printed JSON tool payloads (`160` tokens) and accumulates verbose terminal logs in older turns.
   - Reasoning model enters a 168-token thinking chain for a 11-token answer (`15.27x` Water Index) or repeats identical tool calls until the session budget drains silently.
2. **After `token_calculate` (`safe-minify` / `aggressive` + `block`):**
   - Dry-Run compresses the pretty-printed tool payload from `160` -> `85` tokens (**75 tokens saved, -46.9%**) before sending.
   - In `aggressive` mode, old turns preserve critical entities (file paths such as `src/token_calculate/proxy_service.py:142`, `Command exited with code 1`, and `Decision:` lines) while stripping boilerplate noise.
   - Circuit Breaker (`block`) aborts the live SSE stream as soon as `reasoning_tokens > max_reasoning_tokens` or `consecutive_identical_tool_calls >= limit`, emitting `event: token_calculate_circuit_breaker` + `data: [DONE]` and flagging the high Water Index recommendation.

---

## Sample Session Receipt (Markdown Export)

Output captured from a live localhost proxy session against `gemini-3.1-flash-lite`:

```markdown
# Token Calculate — Session Receipt (`live-smoke`)

- **Generated:** 2026-12-02T21:57:02.154744+00:00
- **Steps:** 2
- **Privacy Mode:** Disabled
- **Compression Mode:** `safe-minify`
- **Circuit Breaker Policy:** `block`

## Financial & Token Summary

| Metric | Value |
| --- | --- |
| Input Tokens | 70 |
| Reasoning Tokens | 168 |
| Output Tokens | 48 |
| Total Tokens | 286 |
| Total Spend | $0.000093 |
| Budget Limit | $5.0000 |
| Remaining Budget | $4.999907 |
| Est. Remaining Requests | ~107064 |
| Saved by Compressor | 0 tokens ($0.000000) |
| Avg Water Index (Thinking/Output) | 15.27x |
| Latest Context Utilization | 0.02% (ok) |
| Circuit Breaker Triggers | 1 |

## Step Breakdown

| # | Time (UTC) | Provider / Model | In | Think | Out | Saved | Cost | Water | Context | CB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 21:57:00 | `gemini/gemini-3.1-flash-lite` | 45 | 0 | 37 | 0 | $0.000019 | 0.00x | 0.0% | ok |
| 2 | 21:57:02 | `gemini/gemini-3.1-flash-lite` | 25 | 168 | 11 | 0 | $0.000074 | 15.27x | 0.0% | block |
```

> **Why `Saved by Compressor` is `0 tokens ($0.000000)` in this sample:** The two prompts used during the `live-smoke` run were short plain-text requests without verbose formatting or pretty-printed JSON tool payloads, so `safe-minify` did not need to trim any tokens on those steps. When requests include indented tool responses or bloated multi-turn history, the compressor reports per-step and cumulative savings automatically (as shown in the Dry-Run `160 -> 85` token scenario above).

---

## Dashboard Screenshots

### Flight Deck Overview & Policy Controls
![Flight Deck KPIs, Context Window Gauge, and Policy Controls](docs/screenshots/dashboard-overview.png)

### Pre-Flight Dry-Run Simulator & What-If Model Matrix
![Pre-Flight Dry-Run Component Breakdown, Forecast Corridor, and What-If Matrix](docs/screenshots/dry-run-what-if.png)

### Live Session Telemetry Log
![Live SSE Session Telemetry Table](docs/screenshots/telemetry-log.png)

---

## Verification

```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\mypy.exe src
```
