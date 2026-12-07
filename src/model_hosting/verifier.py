"""Extensible 3-tier recipe verification engine (pre-flight, live smoke suite, fatal log scanner).

Design goals:
- Composable check registries (`PREFLIGHT_CHECKS`, `LIVE_CHECKS`, `FATAL_LOG_PATTERNS`) so newly
  discovered failure modes from future single-GPU or multi-GPU recipes can be added as small,
  isolated check functions or regex rules without modifying orchestration code.
- Shared per-run context caches (`PreflightContext`, `LiveCheckContext`) to avoid redundant
  Hugging Face / Docker Hub / inference calls across checks.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from .config import Settings
from .engine_metrics import parse_engine_prometheus_metrics
from .providers.base import ProviderError
from .providers.runpod import RunpodProvider
from .providers.vast import VastProvider
from .recipes import Recipe, build_onstart_script

CheckStatus = Literal["pass", "warn", "fail", "skip"]


class CheckResult(BaseModel):
    name: str
    label: str
    status: CheckStatus
    detail: str
    duration_ms: float | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class PreflightReport(BaseModel):
    recipe_id: str
    passed: bool
    warnings: int
    failures: int
    checks: list[CheckResult]
    checked_at: float


class VerificationReport(BaseModel):
    recipe_id: str
    instance_id: str
    passed: bool
    passed_count: int
    failed_count: int
    warn_count: int
    total_count: int
    gpu_name: str | None = None
    actual_context_length: int | None = None
    tokens_per_sec: float | None = None
    ttft_ms: float | None = None
    spec_decode_accept_rate: float | None = None
    checks: list[CheckResult]
    verified_at: float


# ---------------------------------------------------------------------------
# Extensible fatal container log pattern registry (Tier 3 early crash abort)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LogIssuePattern:
    name: str
    pattern: re.Pattern[str]
    hint: str = ""
    ignore_pattern: re.Pattern[str] | None = None


FATAL_LOG_PATTERNS: list[LogIssuePattern] = [
    LogIssuePattern(
        name="cuda_oom",
        pattern=re.compile(r"torch\.OutOfMemoryError|CUDA out of memory", re.IGNORECASE),
        hint="GPU ran out of VRAM during model load or KV allocation; raise min_vram_gb or lower --gpu-memory-utilization.",
    ),
    LogIssuePattern(
        name="kv_cache_oom",
        pattern=re.compile(
            r"ValueError:.*To serve at least one request.*KV cache is needed", re.IGNORECASE
        ),
        hint="Configured --max-model-len exceeds available KV cache; add `--max-model-len auto` or raise min_vram_gb.",
    ),
    LogIssuePattern(
        name="mamba_cache_slots",
        pattern=re.compile(
            r"ValueError:.*max_num_seqs.*exceeds available Mamba cache", re.IGNORECASE
        ),
        hint="Hybrid Mamba/GDN model needs lower `--max-num-seqs` (e.g. 32) or more VRAM.",
    ),
    LogIssuePattern(
        name="no_kernel_image",
        pattern=re.compile(r"CUDA error: no kernel image is available", re.IGNORECASE),
        hint="Image lacks compiled CUDA kernels for this GPU architecture (e.g. sm_120 vs sm_100).",
    ),
    LogIssuePattern(
        name="flashinfer_version_mismatch",
        pattern=re.compile(
            r"flashinfer-cubin version .* does not match flashinfer version|"
            r"flashinfer_jit_cache.*has no attribute",
            re.IGNORECASE,
        ),
        hint="Custom install overwrote flashinfer-python without matching cubin/jit-cache; pass `--no-deps`.",
    ),
    LogIssuePattern(
        name="engine_core_init_failed",
        pattern=re.compile(r"RuntimeError:\s*Engine core initialization failed", re.IGNORECASE),
        hint="vLLM EngineCore crashed during startup; inspect the traceback directly above this line.",
    ),
    LogIssuePattern(
        name="missing_module",
        pattern=re.compile(r"ModuleNotFoundError:\s*No module named", re.IGNORECASE),
        ignore_pattern=re.compile(r"FUSED_FLOW prewarm skipped", re.IGNORECASE),
        hint="Required Python dependency missing in container image.",
    ),
    LogIssuePattern(
        name="nccl_error",
        pattern=re.compile(r"NCCL error|ncclSystemError|ncclUnhandledCudaError", re.IGNORECASE),
        hint="Multi-GPU NCCL communication failure; check SHM size, PCIe/NVLink topology, or NCCL env vars.",
    ),
    LogIssuePattern(
        name="sglang_kv_cache_oom",
        pattern=re.compile(r"Loaded weights leave no GPU memory for the KV cache", re.IGNORECASE),
        hint="Weights fill nearly all GPU VRAM; raise hardware.min_vram_gb or disable speculative draft weights.",
    ),
    LogIssuePattern(
        name="mla_fp8_pe_dim",
        pattern=re.compile(r"pe_dim must be 64 for fp8_ds_mla", re.IGNORECASE),
        hint="vLLM SM120 sparse MLA forces fp8_ds_mla incompatible with this model's pe_dim; use SGLang image instead.",
    ),
    LogIssuePattern(
        name="unsupported_sm_arch",
        pattern=re.compile(r"NotImplementedError:.*requires SM\d+", re.IGNORECASE),
        hint="Model kernels require a specific GPU SM architecture (e.g., SM90 H200 or SM103 B300); restrict allowed_gpus.",
    ),
]


def detect_fatal_log_issue(log_text: str) -> tuple[str, str, str] | None:
    """Scan container logs for known fatal startup errors.

    Returns ``(pattern_name, matched_line, hint)`` or ``None`` if no fatal pattern matches.
    """
    if not log_text:
        return None
    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for rule in FATAL_LOG_PATTERNS:
            if rule.ignore_pattern and rule.ignore_pattern.search(line):
                continue
            if rule.pattern.search(line):
                return rule.name, line[:240], rule.hint
    return None


# ---------------------------------------------------------------------------
# Tier 1: Free Pre-Flight Check Registry
# ---------------------------------------------------------------------------


@dataclass
class PreflightContext:
    recipe: Recipe
    settings: Settings
    client: httpx.AsyncClient
    manager: Any | None = None
    check_offers: bool = True
    provider: str = "vast"
    region: str | None = None
    region_mode: Literal["prefer", "only"] = "prefer"
    cache: dict[str, Any] = field(default_factory=dict)

    def hf_headers(self) -> dict[str, str]:
        if self.settings.hf_token:
            return {"Authorization": f"Bearer {self.settings.hf_token}"}
        return {}

    async def get_hf_repo_info(self) -> tuple[int, dict[str, Any] | None, str | None]:
        """Cached fetch of Hugging Face model metadata with blob sizes."""
        if "hf_repo_info" in self.cache:
            return self.cache["hf_repo_info"]
        url = f"https://huggingface.co/api/models/{self.recipe.model_id}"
        try:
            resp = await self.client.get(
                url, params={"blobs": "true"}, headers=self.hf_headers(), timeout=20.0
            )
            data = resp.json() if resp.status_code == 200 else None
            result = (resp.status_code, data, None)
        except Exception as exc:
            result = (0, None, str(exc))
        self.cache["hf_repo_info"] = result
        return result

    async def get_hf_config(self) -> tuple[int, dict[str, Any] | None, str | None]:
        """Cached fetch of Hugging Face model config.json."""
        if "hf_config" in self.cache:
            return self.cache["hf_config"]
        url = f"https://huggingface.co/{self.recipe.model_id}/resolve/main/config.json"
        try:
            resp = await self.client.get(
                url, headers=self.hf_headers(), follow_redirects=True, timeout=20.0
            )
            data = resp.json() if resp.status_code == 200 else None
            result = (resp.status_code, data, None)
        except Exception as exc:
            result = (0, None, str(exc))
        self.cache["hf_config"] = result
        return result


PreflightCheckFn = Callable[[PreflightContext], Awaitable[CheckResult]]
PREFLIGHT_CHECKS: list[tuple[str, PreflightCheckFn]] = []


def register_preflight_check(name: str) -> Callable[[PreflightCheckFn], PreflightCheckFn]:
    """Register a pre-flight check into the default ordered registry."""

    def decorator(fn: PreflightCheckFn) -> PreflightCheckFn:
        PREFLIGHT_CHECKS.append((name, fn))
        return fn

    return decorator


@register_preflight_check("bash_syntax")
async def check_onstart_bash_syntax(ctx: PreflightContext) -> CheckResult:
    recipe = ctx.recipe
    # Guard against multi-command custom start_command without subshell wrapper
    if recipe.engine == "custom" and recipe.start_command:
        cmd = recipe.start_command.strip()
        if any(sep in cmd for sep in ("&&", "||", ";")) and not (
            cmd.startswith("bash -c ") or cmd.startswith("sh -c ")
        ):
            return CheckResult(
                name="bash_syntax",
                label="Onstart Script",
                status="fail",
                detail=(
                    "Custom start_command chains multiple commands without `bash -c '...'`; "
                    "`build_onstart_script` prefixes `exec`, which will exit after the first command."
                ),
            )

    script = build_onstart_script(recipe, api_key="mh_preflight_key", hf_token="hf_preflight")
    try:
        res = await asyncio.to_thread(
            subprocess.run,
            ["bash", "-n"],
            input=script,
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        return CheckResult(
            name="bash_syntax",
            label="Onstart Script",
            status="skip",
            detail="Local `bash` binary not found; skipped syntax check.",
        )

    if res.returncode != 0:
        return CheckResult(
            name="bash_syntax",
            label="Onstart Script",
            status="fail",
            detail=f"bash -n failed: {(res.stderr or res.stdout).strip()[:200]}",
        )
    return CheckResult(
        name="bash_syntax",
        label="Onstart Script",
        status="pass",
        detail=f"Valid bash onstart script ({len(script)} bytes, engine={recipe.engine}).",
    )


def _extract_int_flag(tokens: list[str], names: tuple[str, ...]) -> int | None:
    for idx, tok in enumerate(tokens):
        for name in names:
            if tok == name and idx + 1 < len(tokens):
                try:
                    return int(tokens[idx + 1])
                except ValueError:
                    return None
            if tok.startswith(f"{name}="):
                try:
                    return int(tok.split("=", 1)[1])
                except ValueError:
                    return None
    return None


@register_preflight_check("multi_gpu_topology")
async def check_multi_gpu_topology(ctx: PreflightContext) -> CheckResult:
    recipe = ctx.recipe
    num_gpus = recipe.hardware.num_gpus
    if num_gpus <= 1:
        return CheckResult(
            name="multi_gpu_topology",
            label="Multi-GPU TP/PP",
            status="skip",
            detail="Single-GPU recipe.",
        )

    tokens = list(recipe.args)
    if recipe.start_command:
        tokens.extend(recipe.start_command.split())

    tp = _extract_int_flag(tokens, ("--tensor-parallel-size", "--tp-size", "--tp", "-tp"))
    pp = _extract_int_flag(tokens, ("--pipeline-parallel-size", "--pp-size", "--pp")) or 1
    if tp is None:
        return CheckResult(
            name="multi_gpu_topology",
            label="Multi-GPU TP/PP",
            status="fail",
            detail=f"Recipe requests {num_gpus} GPUs but sets no --tensor-parallel-size / --tp flag.",
        )

    total_ranks = tp * pp
    if total_ranks != num_gpus:
        return CheckResult(
            name="multi_gpu_topology",
            label="Multi-GPU TP/PP",
            status="fail",
            detail=f"Parallelism mismatch: tp={tp} × pp={pp} = {total_ranks}, but hardware.num_gpus={num_gpus}.",
            metrics={"tp": tp, "pp": pp, "num_gpus": num_gpus},
        )
    return CheckResult(
        name="multi_gpu_topology",
        label="Multi-GPU TP/PP",
        status="pass",
        detail=f"Topology matches hardware ({num_gpus} GPUs: tp={tp}, pp={pp}).",
        metrics={"tp": tp, "pp": pp, "num_gpus": num_gpus},
    )


@register_preflight_check("hf_weights")
async def check_huggingface_weights(ctx: PreflightContext) -> CheckResult:
    recipe = ctx.recipe
    status_code, info, err = await ctx.get_hf_repo_info()
    if err:
        return CheckResult(
            name="hf_weights",
            label="HF Weights & VRAM",
            status="warn",
            detail=f"Could not reach Hugging Face API: {err}",
        )
    if status_code == 404:
        return CheckResult(
            name="hf_weights",
            label="HF Weights & VRAM",
            status="fail",
            detail=f"Hugging Face repo not found (HTTP 404): {recipe.model_id}",
        )
    if status_code in (401, 403):
        return CheckResult(
            name="hf_weights",
            label="HF Weights & VRAM",
            status="fail",
            detail=f"Hugging Face repo requires authentication/access (HTTP {status_code}): {recipe.model_id}",
        )
    if status_code != 200 or not isinstance(info, dict):
        return CheckResult(
            name="hf_weights",
            label="HF Weights & VRAM",
            status="warn",
            detail=f"Unexpected Hugging Face API response (HTTP {status_code}).",
        )

    siblings = info.get("siblings") or []
    safetensors_bytes = 0
    safetensors_files = 0
    bin_bytes = 0
    for s in siblings:
        if not isinstance(s, dict):
            continue
        fname = str(s.get("rfilename") or "")
        size = s.get("size")
        if not isinstance(size, int):
            lfs = s.get("lfs")
            size = lfs["size"] if isinstance(lfs, dict) and isinstance(lfs.get("size"), int) else 0
        if fname.endswith(".safetensors"):
            safetensors_bytes += size
            safetensors_files += 1
        elif fname.endswith(".bin") and "pytorch_model" in fname:
            bin_bytes += size

    weight_bytes = safetensors_bytes if safetensors_bytes > 0 else bin_bytes
    weights_gb = round(weight_bytes / (1024**3), 2)
    gated = bool(info.get("gated"))
    hw = recipe.hardware
    total_vram_gb = hw.num_gpus * hw.min_vram_gb

    metrics: dict[str, Any] = {
        "weights_gb": weights_gb,
        "safetensors_files": safetensors_files,
        "total_min_vram_gb": total_vram_gb,
        "min_disk_gb": hw.min_disk_gb,
        "gated": gated,
    }

    if weights_gb <= 0:
        return CheckResult(
            name="hf_weights",
            label="HF Weights & VRAM",
            status="fail",
            detail=f"No weight files found in {recipe.model_id} (0.0 GB — likely empty placeholder repo).",
            metrics=metrics,
        )

    notes_blob = f"{recipe.description} {recipe.notes}".lower()
    uses_host_offload = (
        any(tok in notes_blob for tok in ("offload", "engram", "ple")) and hw.min_host_ram_gb >= 48
    )

    warnings: list[str] = []
    if gated and not ctx.settings.hf_token:
        warnings.append("repo is gated and HF_TOKEN is not configured")

    if weights_gb + 20.0 > hw.min_disk_gb:
        warnings.append(
            f"min_disk_gb ({hw.min_disk_gb} GB) is tight for {weights_gb:.1f} GB weights + container"
        )

    ratio = weights_gb / max(1, total_vram_gb)
    if ratio >= 0.92 and not uses_host_offload:
        return CheckResult(
            name="hf_weights",
            label="HF Weights & VRAM",
            status="fail",
            detail=(
                f"{weights_gb:.1f} GB weights ({safetensors_files} shards) will likely OOM on "
                f"{hw.num_gpus}× {hw.min_vram_gb} GB ({total_vram_gb} GB total VRAM)."
            ),
            metrics=metrics,
        )

    if ratio >= 0.78 and not uses_host_offload:
        warnings.append(
            f"{weights_gb:.1f} GB weights leave tight KV cache headroom on {total_vram_gb} GB min VRAM"
        )
    elif ratio >= 0.92 and uses_host_offload:
        warnings.append(
            f"{weights_gb:.1f} GB total checkpoint relies on host-RAM offload (≥{hw.min_host_ram_gb} GB RAM)"
        )

    base_detail = (
        f"{weights_gb:.1f} GB ({safetensors_files} safetensors) vs "
        f"{hw.num_gpus}× {hw.min_vram_gb} GB min VRAM ({total_vram_gb} GB total)"
    )
    if warnings:
        return CheckResult(
            name="hf_weights",
            label="HF Weights & VRAM",
            status="warn",
            detail=f"{base_detail} — {'; '.join(warnings)}.",
            metrics=metrics,
        )
    return CheckResult(
        name="hf_weights",
        label="HF Weights & VRAM",
        status="pass",
        detail=f"{base_detail}.",
        metrics=metrics,
    )


def _extract_max_pos_embeddings(cfg: dict[str, Any]) -> int | None:
    for key in ("max_position_embeddings", "max_seq_len", "n_positions"):
        val = cfg.get(key)
        if isinstance(val, int) and val > 0:
            return val
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        for key in ("max_position_embeddings", "max_seq_len"):
            val = text_cfg.get(key)
            if isinstance(val, int) and val > 0:
                return val
    return None


@register_preflight_check("hf_config")
async def check_huggingface_config(ctx: PreflightContext) -> CheckResult:
    recipe = ctx.recipe
    status_code, cfg, err = await ctx.get_hf_config()
    if err:
        return CheckResult(
            name="hf_config",
            label="HF config.json",
            status="warn",
            detail=f"Could not fetch config.json: {err}",
        )
    if status_code != 200 or not isinstance(cfg, dict):
        return CheckResult(
            name="hf_config",
            label="HF config.json",
            status="warn",
            detail=f"config.json unavailable (HTTP {status_code}).",
        )

    max_pos = _extract_max_pos_embeddings(cfg)
    archs = cfg.get("architectures") or []
    arch_str = (
        str(archs[0])
        if isinstance(archs, list) and archs
        else str(cfg.get("model_type") or "unknown")
    )
    has_vision = bool(cfg.get("vision_config"))
    metrics: dict[str, Any] = {
        "architecture": arch_str,
        "max_position_embeddings": max_pos,
        "has_vision_config": has_vision,
    }

    notes: list[str] = [f"arch={arch_str}"]
    warnings: list[str] = []
    if max_pos is not None:
        notes.append(f"native_max_ctx={max_pos:,}")
        if recipe.context_length > max_pos:
            warnings.append(
                f"recipe context_length ({recipe.context_length:,}) exceeds config max_position_embeddings ({max_pos:,})"
            )
    if recipe.vision and not has_vision:
        warnings.append("recipe sets vision=true but config.json has no vision_config")

    if warnings:
        return CheckResult(
            name="hf_config",
            label="HF config.json",
            status="warn",
            detail=f"{', '.join(notes)} — {'; '.join(warnings)}.",
            metrics=metrics,
        )
    return CheckResult(
        name="hf_config",
        label="HF config.json",
        status="pass",
        detail=f"{', '.join(notes)}.",
        metrics=metrics,
    )


def parse_docker_image_ref(image: str) -> tuple[str, str, str]:
    """Parse ``[registry/]repo[:tag]`` into ``(registry, repo, tag)``."""
    ref = image.strip()
    if "@" in ref:
        ref = ref.split("@", 1)[0]
    parts = ref.split("/")
    if len(parts) >= 2 and ("." in parts[0] or ":" in parts[0] or parts[0] == "localhost"):
        registry = parts[0]
        rest = "/".join(parts[1:])
    else:
        registry = "registry-1.docker.io"
        rest = ref
    if ":" in rest:
        repo, tag = rest.rsplit(":", 1)
    else:
        repo, tag = rest, "latest"
    if registry in ("registry-1.docker.io", "docker.io") and "/" not in repo:
        repo = f"library/{repo}"
    if registry == "docker.io":
        registry = "registry-1.docker.io"
    return registry, repo, tag


@register_preflight_check("docker_image")
async def check_docker_image_tag(ctx: PreflightContext) -> CheckResult:
    registry, repo, tag = parse_docker_image_ref(ctx.recipe.image)
    metrics: dict[str, Any] = {"registry": registry, "repo": repo, "tag": tag}

    try:
        headers = {
            "Accept": (
                "application/vnd.docker.distribution.manifest.list.v2+json, "
                "application/vnd.oci.image.index.v1+json, "
                "application/vnd.docker.distribution.manifest.v2+json, "
                "application/vnd.oci.image.manifest.v1+json"
            )
        }
        if registry == "registry-1.docker.io":
            tok_resp = await ctx.client.get(
                "https://auth.docker.io/token",
                params={"service": "registry.docker.io", "scope": f"repository:{repo}:pull"},
                timeout=15.0,
            )
            if tok_resp.status_code == 200:
                token = tok_resp.json().get("token")
                if token:
                    headers["Authorization"] = f"Bearer {token}"
        elif registry == "ghcr.io":
            tok_resp = await ctx.client.get(
                "https://ghcr.io/token",
                params={"scope": f"repository:{repo}:pull"},
                timeout=15.0,
            )
            if tok_resp.status_code == 200:
                token = tok_resp.json().get("token")
                if token:
                    headers["Authorization"] = f"Bearer {token}"

        manifest_url = f"https://{registry}/v2/{repo}/manifests/{tag}"
        resp = await ctx.client.get(manifest_url, headers=headers, timeout=20.0)
    except Exception as exc:
        return CheckResult(
            name="docker_image",
            label="Docker Image Tag",
            status="warn",
            detail=f"Could not reach container registry for {ctx.recipe.image}: {exc}",
            metrics=metrics,
        )

    if resp.status_code == 404:
        return CheckResult(
            name="docker_image",
            label="Docker Image Tag",
            status="fail",
            detail=f"Docker image tag not found (HTTP 404): {ctx.recipe.image}",
            metrics=metrics,
        )
    if resp.status_code != 200:
        return CheckResult(
            name="docker_image",
            label="Docker Image Tag",
            status="warn",
            detail=f"Registry returned HTTP {resp.status_code} for {ctx.recipe.image}.",
            metrics=metrics,
        )

    data = resp.json()
    manifests = data.get("manifests")
    if isinstance(manifests, list) and manifests:
        arches = sorted(
            {
                f"{m.get('platform', {}).get('os', '?')}/{m.get('platform', {}).get('architecture', '?')}"
                for m in manifests
                if isinstance(m, dict)
                and isinstance(m.get("platform"), dict)
                and m.get("platform", {}).get("architecture") not in (None, "unknown")
            }
        )
        metrics["platforms"] = arches
        has_amd64 = any(a == "linux/amd64" for a in arches)
        if arches and not has_amd64:
            return CheckResult(
                name="docker_image",
                label="Docker Image Tag",
                status="fail",
                detail=f"{ctx.recipe.image} exists, but lacks linux/amd64 (found: {', '.join(arches)}).",
                metrics=metrics,
            )
        return CheckResult(
            name="docker_image",
            label="Docker Image Tag",
            status="pass",
            detail=f"Tag verified ({', '.join(arches) or 'manifest list'}).",
            metrics=metrics,
        )

    digest = resp.headers.get("Docker-Content-Digest", "")[:19]
    return CheckResult(
        name="docker_image",
        label="Docker Image Tag",
        status="pass",
        detail=f"Tag verified ({digest or 'single-arch manifest'}).",
        metrics=metrics,
    )


@register_preflight_check("cloud_offers")
async def check_cloud_offers(ctx: PreflightContext) -> CheckResult:
    if not ctx.check_offers:
        return CheckResult(
            name="cloud_offers",
            label="Cloud GPU Offers",
            status="skip",
            detail="Skipped (--no-offers).",
        )

    provider = ctx.provider.lower()
    if ctx.manager is not None:
        try:
            offers = await ctx.manager.search_offers(
                ctx.recipe.id,
                provider_name=provider,
                limit=5,
                region=ctx.region,
                region_mode=ctx.region_mode,
            )
        except ProviderError as exc:
            return CheckResult(
                name="cloud_offers",
                label="Cloud GPU Offers",
                status="warn",
                detail=f"{provider} offer lookup failed: {exc}",
            )
    else:
        if provider == "runpod":
            if not ctx.settings.runpod_api_key:
                return CheckResult(
                    name="cloud_offers",
                    label="Cloud GPU Offers",
                    status="skip",
                    detail="RUNPOD_API_KEY not configured.",
                )
            prov: Any = RunpodProvider(ctx.settings.runpod_api_key)
        else:
            if not ctx.settings.vast_api_key:
                return CheckResult(
                    name="cloud_offers",
                    label="Cloud GPU Offers",
                    status="skip",
                    detail="VAST_API_KEY not configured.",
                )
            prov = VastProvider(ctx.settings.vast_api_key)
        try:
            offers = await prov.search_offers(ctx.recipe.hardware, limit=5)
        except ProviderError as exc:
            return CheckResult(
                name="cloud_offers",
                label="Cloud GPU Offers",
                status="warn",
                detail=f"{provider} offer lookup failed: {exc}",
            )

    if not offers:
        return CheckResult(
            name="cloud_offers",
            label="Cloud GPU Offers",
            status="warn",
            detail=f"No live {provider} offers currently match hardware requirements.",
            metrics={"offer_count": 0, "provider": provider},
        )

    best = offers[0]
    return CheckResult(
        name="cloud_offers",
        label="Cloud GPU Offers",
        status="pass",
        detail=(
            f"{len(offers)}+ {provider} offers available — best: "
            f"{best.num_gpus}× {best.gpu_name} ({best.total_vram_gb:.0f} GB, "
            f"${best.dph_total:.3f}/hr, {best.geolocation or 'n/a'})."
        ),
        metrics={
            "offer_count": len(offers),
            "provider": provider,
            "best_gpu": best.gpu_name,
            "best_dph": best.dph_total,
            "best_offer_id": best.offer_id,
        },
    )


async def run_preflight(
    recipe: Recipe,
    settings: Settings,
    *,
    manager: Any | None = None,
    check_offers: bool = True,
    provider: str = "vast",
    region: str | None = None,
    region_mode: Literal["prefer", "only"] = "prefer",
    only: set[str] | None = None,
    checks: list[tuple[str, PreflightCheckFn]] | None = None,
    client: httpx.AsyncClient | None = None,
) -> PreflightReport:
    """Execute Tier 1 free pre-flight checks for a recipe."""
    selected = checks if checks is not None else PREFLIGHT_CHECKS
    if only:
        selected = [(name, fn) for name, fn in selected if name in only]

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=25.0)
    try:
        ctx = PreflightContext(
            recipe=recipe,
            settings=settings,
            client=http_client,
            manager=manager,
            check_offers=check_offers,
            provider=provider,
            region=region,
            region_mode=region_mode,
        )
        results: list[CheckResult] = []
        for name, fn in selected:
            t0 = time.monotonic()
            try:
                res = await fn(ctx)
            except Exception as exc:
                res = CheckResult(
                    name=name,
                    label=name.replace("_", " ").title(),
                    status="fail",
                    detail=f"Unexpected error: {exc}",
                )
            res.duration_ms = round((time.monotonic() - t0) * 1000.0, 1)
            results.append(res)
    finally:
        if owns_client:
            await http_client.aclose()

    failures = sum(1 for r in results if r.status == "fail")
    warnings = sum(1 for r in results if r.status == "warn")
    return PreflightReport(
        recipe_id=recipe.id,
        passed=failures == 0,
        warnings=warnings,
        failures=failures,
        checks=results,
        checked_at=time.time(),
    )


# ---------------------------------------------------------------------------
# Tier 2: Live 6-Check Instance Verification Registry
# ---------------------------------------------------------------------------


@dataclass
class LiveCheckContext:
    instance: dict[str, Any]
    recipe: Recipe | None
    proxy_base_url: str
    backend_base_url: str | None
    backend_api_key: str
    client: httpx.AsyncClient
    model_name: str
    proxy_api_key: str = "local"
    shared: dict[str, Any] = field(default_factory=dict)

    def proxy_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.proxy_api_key or 'local'}",
            "Content-Type": "application/json",
        }

    def backend_headers(self) -> dict[str, str]:
        if self.backend_api_key:
            return {"Authorization": f"Bearer {self.backend_api_key}"}
        return {}


LiveCheckFn = Callable[[LiveCheckContext], Awaitable[CheckResult]]
LIVE_CHECKS: list[tuple[str, LiveCheckFn]] = []


def register_live_check(name: str) -> Callable[[LiveCheckFn], LiveCheckFn]:
    """Register a live verification check into the default ordered registry."""

    def decorator(fn: LiveCheckFn) -> LiveCheckFn:
        LIVE_CHECKS.append((name, fn))
        return fn

    return decorator


def _extract_max_len_from_models(payload: Any, model_name: str) -> int | None:
    if not isinstance(payload, dict):
        return None
    items = payload.get("data")
    if not isinstance(items, list):
        return None
    fallback: int | None = None
    for item in items:
        if not isinstance(item, dict):
            continue
        raw = item.get("max_model_len") or item.get("context_length")
        if isinstance(raw, int) and raw > 0:
            if item.get("id") == model_name:
                return raw
            if fallback is None:
                fallback = raw
    return fallback


@register_live_check("models_endpoint")
async def check_models_endpoint(ctx: LiveCheckContext) -> CheckResult:
    try:
        resp = await ctx.client.get(
            f"{ctx.proxy_base_url.rstrip('/')}/v1/models",
            headers=ctx.proxy_headers(),
            timeout=15.0,
        )
    except Exception as exc:
        return CheckResult(
            name="models_endpoint",
            label="/v1/models",
            status="fail",
            detail=f"Request failed: {exc}",
        )
    if resp.status_code != 200:
        return CheckResult(
            name="models_endpoint",
            label="/v1/models",
            status="fail",
            detail=f"HTTP {resp.status_code}: {resp.text[:160]}",
        )
    data = resp.json()
    ids = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
    max_len = _extract_max_len_from_models(data, ctx.model_name)

    # Also query backend /v1/models directly if proxy didn't forward max_model_len
    if max_len is None and ctx.backend_base_url:
        try:
            bresp = await ctx.client.get(
                f"{ctx.backend_base_url.rstrip('/')}/v1/models",
                headers=ctx.backend_headers(),
                timeout=10.0,
            )
            if bresp.status_code == 200:
                max_len = _extract_max_len_from_models(bresp.json(), ctx.model_name)
        except Exception:
            pass

    if max_len is not None:
        ctx.shared["actual_context_length"] = max_len

    ok = ctx.model_name in ids
    ctx_note = f", max_model_len={max_len:,}" if max_len else ""
    return CheckResult(
        name="models_endpoint",
        label="/v1/models",
        status="pass" if ok else "fail",
        detail=(
            f"Serving {ctx.model_name}{ctx_note} (models={ids})."
            if ok
            else f"Expected model {ctx.model_name!r} not in {ids}."
        ),
        metrics={"models": ids, "actual_context_length": max_len},
    )


@register_live_check("streaming_chat")
async def check_streaming_chat(ctx: LiveCheckContext) -> CheckResult:
    payload = {
        "model": ctx.model_name,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 512,
        "temperature": 0.0,
        "messages": [
            {"role": "user", "content": "Compute 17 * 23 and reply with just the number."}
        ],
    }
    t0 = time.monotonic()
    first_tok_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunk_count = 0
    completion_tokens = 0
    try:
        async with ctx.client.stream(
            "POST",
            f"{ctx.proxy_base_url.rstrip('/')}/v1/chat/completions",
            headers=ctx.proxy_headers(),
            json=payload,
            timeout=120.0,
        ) as resp:
            status = resp.status_code
            if status != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                return CheckResult(
                    name="streaming_chat",
                    label="Streaming Chat",
                    status="fail",
                    detail=f"HTTP {status}: {body[:180]}",
                )
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                usage = ev.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = usage["completion_tokens"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c or r:
                    if first_tok_t is None:
                        first_tok_t = time.monotonic()
                    chunk_count += 1
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
    except Exception as exc:
        return CheckResult(
            name="streaming_chat",
            label="Streaming Chat",
            status="fail",
            detail=f"Stream error: {exc}",
        )

    total_s = max(0.001, time.monotonic() - t0)
    ttft_ms = round((first_tok_t - t0) * 1000.0, 1) if first_tok_t is not None else None
    gen_s = max(0.05, (time.monotonic() - first_tok_t) if first_tok_t is not None else total_s)
    tok_count = completion_tokens if completion_tokens > 0 else chunk_count
    tok_s = round(tok_count / gen_s, 1) if tok_count > 0 else None

    full_content = "".join(content_parts).strip()
    full_reasoning = "".join(reasoning_parts)
    ctx.shared["streaming_content"] = full_content
    ctx.shared["streaming_reasoning"] = full_reasoning
    ctx.shared["ttft_ms"] = ttft_ms
    ctx.shared["tokens_per_sec"] = tok_s

    has_answer = "391" in full_content
    ok = bool(full_content) and has_answer
    status_val: CheckStatus = "pass" if ok else ("warn" if full_content else "fail")
    detail = (
        f"TTFT {ttft_ms or 0:.0f} ms, {tok_s or 0:.1f} tok/s, reply={full_content[:60]!r}"
        if full_content
        else "Received empty content stream."
    )
    if full_content and not has_answer:
        detail += " (expected '391')"
    return CheckResult(
        name="streaming_chat",
        label="Streaming Chat",
        status=status_val,
        detail=detail,
        metrics={
            "ttft_ms": ttft_ms,
            "tokens_per_sec": tok_s,
            "completion_tokens": tok_count,
            "content_preview": full_content[:120],
        },
    )


_THINK_TAG_RE = re.compile(r"</?(?:think|thought|reasoning)>|<\|thought\|>", re.IGNORECASE)


@register_live_check("reasoning_parser")
async def check_reasoning_parser(ctx: LiveCheckContext) -> CheckResult:
    content = str(ctx.shared.get("streaming_content") or "")
    reasoning = str(ctx.shared.get("streaming_reasoning") or "")

    # If streaming_chat didn't run (e.g. --only reasoning_parser), issue a minimal request
    if not content and not reasoning:
        try:
            resp = await ctx.client.post(
                f"{ctx.proxy_base_url.rstrip('/')}/v1/chat/completions",
                headers=ctx.proxy_headers(),
                json={
                    "model": ctx.model_name,
                    "max_tokens": 512,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": "What is 17 * 23?"}],
                },
                timeout=90.0,
            )
            if resp.status_code == 200:
                msg = (resp.json().get("choices") or [{}])[0].get("message") or {}
                content = str(msg.get("content") or "")
                reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        except Exception as exc:
            return CheckResult(
                name="reasoning_parser",
                label="Reasoning Parser",
                status="fail",
                detail=f"Probe failed: {exc}",
            )

    leaked = bool(_THINK_TAG_RE.search(content))
    if leaked:
        return CheckResult(
            name="reasoning_parser",
            label="Reasoning Parser",
            status="fail",
            detail="Raw <think>/<thought> tag leaked into assistant content (check --reasoning-parser).",
            metrics={"reasoning_chars": len(reasoning), "leaked_think_tag": True},
        )
    if reasoning:
        return CheckResult(
            name="reasoning_parser",
            label="Reasoning Parser",
            status="pass",
            detail=f"Clean reasoning separation ({len(reasoning)} chars, no leaked tags).",
            metrics={"reasoning_chars": len(reasoning), "leaked_think_tag": False},
        )
    return CheckResult(
        name="reasoning_parser",
        label="Reasoning Parser",
        status="pass",
        detail="No leaked think tags (model answered directly without reasoning trace).",
        metrics={"reasoning_chars": 0, "leaked_think_tag": False},
    )


@register_live_check("tool_calling")
async def check_tool_calling(ctx: LiveCheckContext) -> CheckResult:
    payload = {
        "model": ctx.model_name,
        "max_tokens": 512,
        "temperature": 0.0,
        "tool_choice": "auto",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": "Call get_weather for Dublin right now.",
            }
        ],
    }
    try:
        resp = await ctx.client.post(
            f"{ctx.proxy_base_url.rstrip('/')}/v1/chat/completions",
            headers=ctx.proxy_headers(),
            json=payload,
            timeout=90.0,
        )
    except Exception as exc:
        return CheckResult(
            name="tool_calling",
            label="Tool Calling",
            status="fail",
            detail=f"Request failed: {exc}",
        )
    if resp.status_code != 200:
        return CheckResult(
            name="tool_calling",
            label="Tool Calling",
            status="fail",
            detail=f"HTTP {resp.status_code}: {resp.text[:180]}",
        )
    body = resp.json()
    msg = (body.get("choices") or [{}])[0].get("message") or {}
    tcs = msg.get("tool_calls") or []
    if not isinstance(tcs, list) or not tcs:
        return CheckResult(
            name="tool_calling",
            label="Tool Calling",
            status="fail",
            detail=f"No structured tool_calls returned (content={str(msg.get('content') or '')[:100]!r}).",
        )

    fn = (tcs[0].get("function") or {}) if isinstance(tcs[0], dict) else {}
    fn_name = str(fn.get("name") or "")
    raw_args = fn.get("arguments")
    parsed_args: Any = None
    try:
        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError:
        return CheckResult(
            name="tool_calling",
            label="Tool Calling",
            status="fail",
            detail=f"Tool call {fn_name!r} emitted invalid JSON arguments: {str(raw_args)[:100]!r}",
        )

    ok = (
        fn_name == "get_weather" and isinstance(parsed_args, dict) and bool(parsed_args.get("city"))
    )
    return CheckResult(
        name="tool_calling",
        label="Tool Calling",
        status="pass" if ok else "warn",
        detail=f"Called {fn_name}({json.dumps(parsed_args)}).",
        metrics={"tool_name": fn_name, "arguments": parsed_args},
    )


@register_live_check("anthropic_messages")
async def check_anthropic_messages(ctx: LiveCheckContext) -> CheckResult:
    headers = {
        "x-api-key": ctx.proxy_api_key or "local",
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": ctx.model_name,
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "Reply with only the single word PONG."}],
    }
    try:
        resp = await ctx.client.post(
            f"{ctx.proxy_base_url.rstrip('/')}/v1/messages",
            headers=headers,
            json=payload,
            timeout=90.0,
        )
    except Exception as exc:
        return CheckResult(
            name="anthropic_messages",
            label="Anthropic /v1/messages",
            status="fail",
            detail=f"Request failed: {exc}",
        )
    if resp.status_code != 200:
        return CheckResult(
            name="anthropic_messages",
            label="Anthropic /v1/messages",
            status="fail",
            detail=f"HTTP {resp.status_code}: {resp.text[:180]}",
        )
    data = resp.json()
    blocks = data.get("content") or []
    texts = [
        str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
    ]
    joined = "".join(texts).strip()
    mode = "native" if ctx.instance.get("anthropic_native") else "proxy-translated"
    if not joined:
        return CheckResult(
            name="anthropic_messages",
            label="Anthropic /v1/messages",
            status="fail",
            detail=f"Returned empty content blocks ({mode}).",
        )
    return CheckResult(
        name="anthropic_messages",
        label="Anthropic /v1/messages",
        status="pass",
        detail=f"Valid response ({mode}): {joined[:60]!r}.",
        metrics={"mode": mode, "text_preview": joined[:80]},
    )


@register_live_check("metrics_telemetry")
async def check_metrics_and_telemetry(ctx: LiveCheckContext) -> CheckResult:
    if not ctx.backend_base_url:
        return CheckResult(
            name="metrics_telemetry",
            label="Engine /metrics",
            status="skip",
            detail="No direct/tunnel backend URL available for /metrics scrape.",
        )
    try:
        resp = await ctx.client.get(
            f"{ctx.backend_base_url.rstrip('/')}/metrics",
            headers=ctx.backend_headers(),
            timeout=10.0,
        )
    except Exception as exc:
        return CheckResult(
            name="metrics_telemetry",
            label="Engine /metrics",
            status="warn",
            detail=f"Could not scrape /metrics: {exc}",
        )
    if resp.status_code != 200:
        return CheckResult(
            name="metrics_telemetry",
            label="Engine /metrics",
            status="warn",
            detail=f"/metrics returned HTTP {resp.status_code}.",
        )

    snap = parse_engine_prometheus_metrics(resp.text)
    if snap.spec_decode_accept_rate is not None:
        ctx.shared["spec_decode_accept_rate"] = snap.spec_decode_accept_rate

    parts: list[str] = ["Prometheus /metrics healthy"]
    if snap.kv_cache_size_tokens is not None:
        parts.append(f"kv_pool={snap.kv_cache_size_tokens:,} tok")
    if snap.prefix_cache_hit_rate_pct is not None:
        parts.append(f"cache_hit={snap.prefix_cache_hit_rate_pct:.1f}%")
    if snap.spec_decode_accept_rate is not None:
        parts.append(f"spec_accept={snap.spec_decode_accept_rate:.2f}")

    return CheckResult(
        name="metrics_telemetry",
        label="Engine /metrics",
        status="pass",
        detail=" · ".join(parts) + ".",
        metrics={
            "kv_cache_size_tokens": snap.kv_cache_size_tokens,
            "kv_cache_usage_pct": snap.kv_cache_usage_pct,
            "prefix_cache_hit_rate_pct": snap.prefix_cache_hit_rate_pct,
            "spec_decode_accept_rate": snap.spec_decode_accept_rate,
        },
    )


async def run_live_verification(
    instance: dict[str, Any],
    *,
    recipe: Recipe | None = None,
    proxy_base_url: str,
    proxy_api_key: str = "local",
    backend_base_url: str | None = None,
    only: set[str] | None = None,
    checks: list[tuple[str, LiveCheckFn]] | None = None,
    client: httpx.AsyncClient | None = None,
) -> VerificationReport:
    """Execute Tier 2 live verification suite against a ready instance."""
    selected = checks if checks is not None else LIVE_CHECKS
    if only:
        selected = [(name, fn) for name, fn in selected if name in only]

    model_name = str(instance.get("served_model_name") or instance.get("model_id") or "")
    effective_backend = backend_base_url
    if effective_backend is None:
        local_port = instance.get("local_port")
        if local_port:
            effective_backend = f"http://127.0.0.1:{local_port}"
        elif instance.get("direct_url"):
            effective_backend = str(instance["direct_url"])

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=120.0)
    try:
        ctx = LiveCheckContext(
            instance=instance,
            recipe=recipe,
            proxy_base_url=proxy_base_url,
            backend_base_url=effective_backend,
            backend_api_key=str(instance.get("api_key") or ""),
            client=http_client,
            model_name=model_name,
            proxy_api_key=proxy_api_key,
        )
        results: list[CheckResult] = []
        for name, fn in selected:
            t0 = time.monotonic()
            try:
                res = await fn(ctx)
            except Exception as exc:
                res = CheckResult(
                    name=name,
                    label=name.replace("_", " ").title(),
                    status="fail",
                    detail=f"Unexpected error: {exc}",
                )
            res.duration_ms = round((time.monotonic() - t0) * 1000.0, 1)
            results.append(res)
    finally:
        if owns_client:
            await http_client.aclose()

    passed_count = sum(1 for r in results if r.status == "pass")
    failed_count = sum(1 for r in results if r.status == "fail")
    warn_count = sum(1 for r in results if r.status == "warn")
    actual_ctx = ctx.shared.get("actual_context_length") or instance.get("actual_context_length")

    return VerificationReport(
        recipe_id=str(instance.get("recipe_id") or (recipe.id if recipe else "")),
        instance_id=str(instance.get("id") or ""),
        passed=failed_count == 0 and passed_count > 0,
        passed_count=passed_count,
        failed_count=failed_count,
        warn_count=warn_count,
        total_count=len(results),
        gpu_name=str(instance.get("gpu_name") or "") or None,
        actual_context_length=int(actual_ctx) if isinstance(actual_ctx, int) else None,
        tokens_per_sec=(
            float(ctx.shared["tokens_per_sec"])
            if ctx.shared.get("tokens_per_sec") is not None
            else None
        ),
        ttft_ms=(float(ctx.shared["ttft_ms"]) if ctx.shared.get("ttft_ms") is not None else None),
        spec_decode_accept_rate=(
            float(ctx.shared["spec_decode_accept_rate"])
            if ctx.shared.get("spec_decode_accept_rate") is not None
            else None
        ),
        checks=results,
        verified_at=time.time(),
    )
