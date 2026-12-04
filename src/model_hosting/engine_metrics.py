"""Lightweight Prometheus /metrics parser for vLLM and SGLang prefix caching, KV cache, and spec-decode stats."""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

_METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[Nn]a[Nn]|[+-]?[Ii]nf)$"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


@dataclass
class EngineMetricsSnapshot:
    prefix_cache_queries: int = 0
    prefix_cache_hits: int = 0
    prefix_cache_hit_rate_gauge_pct: float | None = None
    kv_cache_usage_pct: float | None = None
    kv_cache_size_tokens: int | None = None
    kv_cache_dtype: str | None = None
    kv_cache_block_size: int | None = None
    spec_decode_drafts: int = 0
    spec_decode_accepted: int = 0
    spec_decode_accept_rate: float | None = None
    requests_running: int = 0

    @property
    def prefix_cache_hit_rate_pct(self) -> float | None:
        if self.prefix_cache_queries > 0:
            return round((self.prefix_cache_hits / self.prefix_cache_queries) * 100.0, 2)
        if self.prefix_cache_hit_rate_gauge_pct is not None:
            return round(self.prefix_cache_hit_rate_gauge_pct, 2)
        return None


def parse_engine_prometheus_metrics(text: str) -> EngineMetricsSnapshot:
    """Parse vLLM and SGLang Prometheus metrics from raw /metrics exposition text."""
    snap = EngineMetricsSnapshot()
    kv_usages: list[float] = []
    cache_hit_gauges: list[float] = []
    spec_accept_lengths: list[float] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE_RE.match(line)
        if not match:
            continue
        name, labels_raw, val_str = match.groups()
        try:
            val = float(val_str)
        except ValueError:
            continue
        if val != val:  # NaN check
            continue

        # ---- Prefix / Radix cache counters (vLLM + SGLang) ----
        if name in (
            "vllm:prefix_cache_queries_total",
            "vllm:prefix_cache_queries",
            "vllm:external_prefix_cache_queries_total",
            "vllm:external_prefix_cache_queries",
            "sglang:prompt_tokens_total",
        ):
            snap.prefix_cache_queries += int(val)
        elif name in (
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_hits",
            "vllm:external_prefix_cache_hits_total",
            "vllm:external_prefix_cache_hits",
            "sglang:cached_tokens_total",
        ):
            snap.prefix_cache_hits += int(val)
        elif name in ("sglang:cache_hit_rate",):
            # SGLang emits 0.0..1.0 ratio
            pct = val * 100.0 if val <= 1.0 else val
            cache_hit_gauges.append(pct)

        # ---- KV cache utilization (vLLM + SGLang) ----
        elif name in (
            "vllm:kv_cache_usage_perc",
            "vllm:gpu_cache_usage_perc",
            "sglang:token_usage",
        ):
            kv_usages.append(val * 100.0 if val <= 1.0 else val)

        # ---- Active requests ----
        elif name in ("vllm:num_requests_running", "sglang:num_running_reqs"):
            snap.requests_running += int(val)

        # ---- Speculative decoding / MTP / EAGLE ----
        elif name in ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts"):
            snap.spec_decode_drafts += int(val)
        elif name in (
            "vllm:spec_decode_num_accepted_tokens_total",
            "vllm:spec_decode_num_accepted_tokens",
        ):
            snap.spec_decode_accepted += int(val)
        elif name in ("sglang:spec_accept_length", "sglang:spec_accept_rate"):
            if val > 0:
                spec_accept_lengths.append(val)

        # ---- vLLM cache config labels ----
        elif name == "vllm:cache_config_info" and labels_raw:
            labels = dict(_LABEL_RE.findall(labels_raw))
            size_str = labels.get("kv_cache_size_tokens")
            if size_str and size_str.isdigit():
                snap.kv_cache_size_tokens = int(size_str)
            block_str = labels.get("block_size")
            if block_str and block_str.isdigit():
                snap.kv_cache_block_size = int(block_str)
            if labels.get("cache_dtype"):
                snap.kv_cache_dtype = labels["cache_dtype"]

    if kv_usages:
        snap.kv_cache_usage_pct = round(sum(kv_usages) / len(kv_usages), 2)
    if cache_hit_gauges:
        snap.prefix_cache_hit_rate_gauge_pct = round(
            sum(cache_hit_gauges) / len(cache_hit_gauges), 2
        )
    if snap.spec_decode_drafts > 0:
        snap.spec_decode_accept_rate = round(snap.spec_decode_accepted / snap.spec_decode_drafts, 2)
    elif spec_accept_lengths:
        snap.spec_decode_accept_rate = round(sum(spec_accept_lengths) / len(spec_accept_lengths), 2)

    return snap


async def fetch_engine_metrics(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str = "",
    timeout: float = 2.5,
) -> EngineMetricsSnapshot | None:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        resp = await client.get(f"{base_url.rstrip('/')}/metrics", headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return None
        return parse_engine_prometheus_metrics(resp.text)
    except Exception:
        return None


# Backwards-compatible aliases
parse_vllm_prometheus_metrics = parse_engine_prometheus_metrics
fetch_vllm_metrics = fetch_engine_metrics
