"""Agent CLI discovery and launch-spec builders for Claude Code, Codex, Kolega Code, Pi, OpenCode, and OMP."""

from __future__ import annotations

import json
import os
import shlex
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

AGENT_ALIASES: dict[str, str] = {
    "claude": "claude",
    "claude-code": "claude",
    "cc": "claude",
    "codex": "codex",
    "openai-codex": "codex",
    "kolega-code": "kolega-code",
    "kolega": "kolega-code",
    "kc": "kolega-code",
    "opencode": "opencode",
    "oc": "opencode",
    "pi": "pi",
    "omp": "omp",
    "oh-my-pi": "omp",
}

AGENT_BINARIES: dict[str, tuple[str, ...]] = {
    "claude": ("claude",),
    "codex": ("codex",),
    "kolega-code": ("kolega-code",),
    "opencode": ("opencode",),
    "pi": ("pi",),
    "omp": ("omp",),
}

EXTRA_BIN_DIRS = (
    Path.home() / ".local" / "bin",
    Path.home() / ".bun" / "bin",
    Path.home() / "Library" / "Application Support" / "reflex" / "bun" / "bin",
    Path("/opt/homebrew/bin"),
    Path("/usr/local/bin"),
)


@dataclass
class AgentLaunchSpec:
    agent: str
    binary: str
    argv: list[str]
    env_overrides: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    model: str = "default"
    protocol: str = "openai"
    context_length: int = 262144
    config_file_update: tuple[Path, str] | None = None

    def format_shell_preview(self) -> str:
        env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in self.env_overrides.items())
        cmd_str = " ".join(shlex.quote(a) for a in self.argv)
        return f"{env_prefix} {cmd_str}".strip() if env_prefix else cmd_str

    def apply_config_updates(self) -> None:
        """Persist any sidecar provider config (e.g. ~/.pi/agent/models.json or ~/.omp/agent/models.yml)."""
        if not self.config_file_update:
            return
        path, content = self.config_file_update
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def normalize_agent_name(name: str) -> str:
    key = name.strip().lower()
    if key not in AGENT_ALIASES:
        supported = ", ".join(sorted(AGENT_BINARIES.keys()))
        raise ValueError(f"Unsupported agent '{name}'. Supported agents: {supported}")
    return AGENT_ALIASES[key]


def find_agent_binary(agent: str) -> str | None:
    canonical = normalize_agent_name(agent)
    candidates = AGENT_BINARIES[canonical]
    for bin_name in candidates:
        found = shutil.which(bin_name)
        if found:
            return found
    for d in EXTRA_BIN_DIRS:
        for bin_name in candidates:
            path = d / bin_name
            try:
                if path.exists() and os.access(path, os.X_OK):
                    return str(path)
            except PermissionError:
                continue
    return None


def detect_installed_agents() -> dict[str, str | None]:
    return {agent: find_agent_binary(agent) for agent in AGENT_BINARIES}


def _toml_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _merge_pi_models_json(
    path: Path,
    *,
    openai_url: str,
    model: str,
    context_length: int,
    max_output_tokens: int,
    vision: bool,
) -> str:
    existing: dict[str, Any] = {}
    try:
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
    except Exception:
        existing = {}

    providers = existing.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        existing["providers"] = providers

    providers["model-hosting"] = {
        "baseUrl": openai_url,
        "api": "openai-completions",
        "apiKey": "MH_PROXY_API_KEY",
        "models": [
            {
                "id": model,
                "name": f"{model} (Model Hosting)",
                "reasoning": True,
                "input": ["text", "image"] if vision else ["text"],
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "contextWindow": int(context_length),
                "maxTokens": int(max_output_tokens),
            }
        ],
    }
    return json.dumps(existing, indent=2) + "\n"


def _merge_omp_models_yml(
    path: Path,
    *,
    openai_url: str,
    model: str,
    context_length: int,
    max_output_tokens: int,
    vision: bool,
) -> str:
    existing: dict[str, Any] = {}
    try:
        if path.is_file():
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
    except Exception:
        existing = {}

    providers = existing.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        existing["providers"] = providers

    providers["model-hosting"] = {
        "baseUrl": openai_url,
        "api": "openai-completions",
        "apiKey": "$MH_PROXY_API_KEY",
        "models": [
            {
                "id": model,
                "name": f"{model} (Model Hosting)",
                "reasoning": True,
                "input": ["text", "image"] if vision else ["text"],
                "contextWindow": int(context_length),
                "maxTokens": int(max_output_tokens),
            }
        ],
    }
    return yaml.safe_dump(existing, sort_keys=False, allow_unicode=True)


def build_agent_launch(
    *,
    agent: str,
    base_url: str,
    model: str,
    api_key: str = "local-proxy",
    context_length: int = 262144,
    max_output_tokens: int = 32768,
    vision: bool = True,
    style: str | None = None,
    cwd: str | None = None,
    extra_args: list[str] | None = None,
    binary_override: str | None = None,
) -> AgentLaunchSpec:
    canonical = normalize_agent_name(agent)
    binary = binary_override or find_agent_binary(canonical)
    if not binary:
        expected = " or ".join(AGENT_BINARIES[canonical])
        raise FileNotFoundError(
            f"Could not find installed binary for '{canonical}' ({expected}) in PATH or ~/.local/bin."
        )

    base = base_url.rstrip("/")
    openai_url = f"{base}/v1"
    key = api_key.strip() or "local-proxy"
    args = list(extra_args or [])

    if canonical == "claude":
        env = {
            "ANTHROPIC_BASE_URL": base,
            "ANTHROPIC_API_KEY": key,
            "ANTHROPIC_AUTH_TOKEN": key,
            "ANTHROPIC_MODEL": model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
            "ANTHROPIC_SMALL_FAST_MODEL": model,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }
        argv = [binary, "--model", model, *args]
        return AgentLaunchSpec(
            agent="claude",
            binary=binary,
            argv=argv,
            env_overrides=env,
            cwd=cwd,
            model=model,
            protocol="anthropic",
            context_length=context_length,
        )

    if canonical == "codex":
        env = {
            "OPENAI_API_KEY": key,
            "OPENAI_BASE_URL": openai_url,
        }
        argv = [
            binary,
            "-c",
            'model_provider="model-hosting"',
            "-c",
            f"model={_toml_quote(model)}",
            "-c",
            'model_providers.model-hosting.name="Model Hosting Proxy"',
            "-c",
            f"model_providers.model-hosting.base_url={_toml_quote(openai_url)}",
            "-c",
            'model_providers.model-hosting.wire_api="responses"',
            "-c",
            'model_providers.model-hosting.env_key="OPENAI_API_KEY"',
            "-c",
            f"model_context_window={int(context_length)}",
        ]
        if cwd and "-C" not in args and "--cd" not in args:
            argv.extend(["-C", cwd])
        argv.extend(args)
        return AgentLaunchSpec(
            agent="codex",
            binary=binary,
            argv=argv,
            env_overrides=env,
            cwd=cwd,
            model=model,
            protocol="openai_responses",
            context_length=context_length,
        )

    if canonical == "opencode":
        oc_config = {
            "$schema": "https://opencode.ai/config.json",
            "provider": {
                "model-hosting": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Model Hosting Proxy",
                    "options": {
                        "baseURL": openai_url,
                        "apiKey": key,
                    },
                    "models": {
                        model: {
                            "name": model,
                            "limit": {
                                "context": int(context_length),
                                "output": int(max_output_tokens),
                            },
                        }
                    },
                }
            },
            "model": f"model-hosting/{model}",
            "small_model": f"model-hosting/{model}",
        }
        env = {
            "OPENCODE_CONFIG_CONTENT": json.dumps(oc_config),
            "OPENAI_API_KEY": key,
        }
        argv = [binary, "-m", f"model-hosting/{model}", *args]
        if cwd and not args:
            argv.append(cwd)
        return AgentLaunchSpec(
            agent="opencode",
            binary=binary,
            argv=argv,
            env_overrides=env,
            cwd=cwd,
            model=model,
            protocol="openai",
            context_length=context_length,
        )

    if canonical == "pi":
        pi_dir = Path(os.environ.get("PI_CODING_AGENT_DIR") or (Path.home() / ".pi" / "agent"))
        models_path = pi_dir / "models.json"
        merged = _merge_pi_models_json(
            models_path,
            openai_url=openai_url,
            model=model,
            context_length=context_length,
            max_output_tokens=max_output_tokens,
            vision=vision,
        )
        env = {"MH_PROXY_API_KEY": key}
        argv = [binary, "--provider", "model-hosting", "--model", model, "--api-key", key, *args]
        return AgentLaunchSpec(
            agent="pi",
            binary=binary,
            argv=argv,
            env_overrides=env,
            cwd=cwd,
            model=model,
            protocol="openai",
            context_length=context_length,
            config_file_update=(models_path, merged),
        )

    if canonical == "omp":
        omp_dir = Path.home() / ".omp" / "agent"
        models_path = omp_dir / "models.yml"
        merged = _merge_omp_models_yml(
            models_path,
            openai_url=openai_url,
            model=model,
            context_length=context_length,
            max_output_tokens=max_output_tokens,
            vision=vision,
        )
        env = {"MH_PROXY_API_KEY": key}
        argv = [
            binary,
            f"--model=model-hosting/{model}",
            f"--smol=model-hosting/{model}",
            f"--api-key={key}",
        ]
        if cwd and not any(a.startswith("--cwd") for a in args):
            argv.append(f"--cwd={cwd}")
        argv.extend(args)
        return AgentLaunchSpec(
            agent="omp",
            binary=binary,
            argv=argv,
            env_overrides=env,
            cwd=cwd,
            model=model,
            protocol="openai",
            context_length=context_length,
            config_file_update=(models_path, merged),
        )

    # Kolega Code (`kolega-code`)
    wire_style = style or "openai_chat"
    if wire_style not in ("openai_chat", "openai_responses", "anthropic"):
        raise ValueError(
            "style for kolega-code must be one of: openai_chat, openai_responses, anthropic"
        )

    endpoint_url = base if wire_style == "anthropic" else openai_url
    thinking_mode = {
        "anthropic": "anthropic_budget",
        "openai_chat": "openai_reasoning_effort",
        "openai_responses": "openai_responses_reasoning",
    }[wire_style]

    subcommand = "tui"
    tail_args = args
    if args and args[0] in ("tui", "ask"):
        subcommand = args[0]
        tail_args = args[1:]

    argv = [
        binary,
        subcommand,
        "--endpoint-url",
        endpoint_url,
        "--endpoint-style",
        wire_style,
        "--endpoint-api-key",
        key,
        "--provider",
        "custom:cli",
        "--model",
        model,
        "--fast-provider",
        "custom:cli",
        "--fast-model",
        model,
        "--endpoint-context",
        str(int(context_length)),
        "--endpoint-max-output",
        str(int(max_output_tokens)),
        "--endpoint-thinking",
        thinking_mode,
        "--endpoint-reasoning",
        "auto",
    ]
    if vision:
        argv.append("--endpoint-vision")
    argv.extend(tail_args)
    if subcommand == "tui" and cwd and not any(not a.startswith("-") for a in tail_args):
        argv.append(cwd)

    return AgentLaunchSpec(
        agent="kolega-code",
        binary=binary,
        argv=argv,
        env_overrides={},
        cwd=cwd,
        model=model,
        protocol=wire_style,
        context_length=context_length,
    )
