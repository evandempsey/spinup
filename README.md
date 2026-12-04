# Spinup (`mh`)

[![CI](https://github.com/evandempsey/spinup/actions/workflows/ci.yml/badge.svg)](https://github.com/evandempsey/spinup/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)

Spin up open-weight LLMs on **Vast.ai** and **Runpod** GPUs in one click (or one command), route all your local coding agents through a single **OpenAI + Anthropic + Responses local proxy**, inspect live requests and prompt-cache efficiency, and automatically stop or destroy idle GPUs so you never burn money overnight.

Pre-configured out of the box with recipes for **`Qwen/Qwen4-35B-A3B-FP8`** (single 96 GB RTX PRO 6000 · 1M context · NVFP4 KV cache, 80 GB+ FP8, and 48 GB budget profiles), plus **vLLM** and **SGLang** recipes.

## Features

- **Declarative Model Recipes (`recipes/*.yaml`)** — Encode engine (`vllm` / `sglang` / `custom`), Docker image, serving flags (tool calling, reasoning parser, MTP speculative decoding, KV cache dtype), and GPU/RAM/disk/bandwidth requirements once — editable directly in the dashboard.
- **Multi-Cloud Provisioner (Vast.ai & Runpod)** — Searches and ranks verified GPU offers matching each recipe's VRAM, CUDA compute capability, CPU architecture (`amd64`), host RAM, disk space, and download speed, with a persistent **host blocklist** for avoiding flaky machines.
- **Zero-Config SSH Tunneling + Automatic Direct Fallback** — Opens an encrypted SSH local port-forward (`127.0.0.1:<port> -> remote:8000`) and automatically fails over to the authenticated direct port if a host's SSH daemon misbehaves.
- **Universal Local Proxy (`http://127.0.0.1:41880`)**:
  - **OpenAI:** `/v1/models`, `/v1/chat/completions`, `/v1/completions`
  - **OpenAI Responses:** `/v1/responses` (for Codex CLI & OpenAI Responses SDK)
  - **Anthropic:** `/v1/messages`, `/v1/messages/count_tokens` (native pass-through with automatic bidirectional OpenAI↔Anthropic translation fallback on `404`/`405`/`501`)
  - Routes `default` (and optionally unknown model aliases) straight to your active GPU.
- **One-Command Coding Agent Launchers (`mh run`)** — Pre-wires **Claude Code**, **Codex**, **Kolega Code**, **OpenCode**, **Pi**, and **OMP** to your active GPU.
- **Prompt Caching & Real GPU-Time Telemetry** — Scrapes vLLM and SGLang Prometheus `/metrics` (prefix/Radix cache hit rate, KV cache usage, MTP/EAGLE speculative decode acceptance), detects per-request cached tokens even when `vllm-frontend-rs` omits `prompt_tokens_details`, and computes real input/output `$/1M` pricing (with an **Include idle / Compute only** toggle).
- **Guardrails** — Configurable **idle auto-destroy (`$0/hr`) / auto-stop**, hard **per-instance spend caps**, and macOS desktop notifications.
- **Light & Dark Web Dashboard** — Real browser routing (`/instances`, `/requests`, `/metrics`, `/recipes`), live VRAM/RAM/cache telemetry bars, 1-click live benchmark, formatted Request Inspector, and per-server / per-model / per-recipe / per-protocol Metrics.

## Quickstart

### 1. Configure Environment

```bash
cp .env.example .env
# Edit .env and set VAST_API_KEY (and/or RUNPOD_API_KEY)
# Optionally set HF_TOKEN for gated models or faster Hugging Face downloads
```

Make sure your SSH public key (`~/.ssh/id_ed25519.pub`) is added to your Vast.ai account (or click **Add Local SSH Key to Vast** in the dashboard).

### 2. Install & Verify

```bash
uv sync
uv run mh doctor
```

### 3. Build the Web Dashboard

```bash
npm --prefix web install
npm --prefix web run build
```

### 4. Start the Local Control Plane & Proxy

```bash
uv run mh serve
```

Open the dashboard at **http://127.0.0.1:41880**.

### 5. Spin Up a Model & Launch a Coding Agent

```bash
# Inspect live Vast.ai single RTX PRO 6000 (96GB) offers for Qwen4-35B-A3B (1M context)
uv run mh offers qwen4-35b-a3b-rtx6000

# Launch on the cheapest verified RTX PRO 6000 and wait until healthy
uv run mh up qwen4-35b-a3b-rtx6000 --wait

# Launch any supported coding agent pre-wired to your active GPU
uv run mh run kolega-code --dir ~/git/my-project
uv run mh run claude --dir ~/git/my-project
uv run mh run codex --dir ~/git/my-project
uv run mh run opencode --dir ~/git/my-project
uv run mh run pi --dir ~/git/my-project
uv run mh run omp --dir ~/git/my-project

# Check status, spend, and idle countdown
uv run mh status

# Tail remote engine logs
uv run mh logs <instance-id>

# Stop (keeps disk) or Destroy ($0/hr)
uv run mh stop <instance-id>
uv run mh down <instance-id>
```

## Development & Code Quality

```bash
# Install dev dependencies (pytest, ruff, ty)
uv sync

# Run Python lint, format check, type check, and tests
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest

# Type-check & build the React/TypeScript dashboard
npm --prefix web run build

# Enable local git pre-commit hook (runs ruff, ty, tsc, and pytest before every commit)
git config core.hooksPath .githooks
```

## License

[MIT](LICENSE)
