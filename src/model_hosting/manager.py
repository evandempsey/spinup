"""Instance lifecycle manager: multi-provider launch, telemetry sync, SSH tunneling, notifications, spend caps & idle auto-shutdown."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
import uuid
from typing import Any

import httpx

from model_hosting.config import Settings
from model_hosting.db import Database
from model_hosting.engine_metrics import fetch_vllm_metrics
from model_hosting.notify import send_desktop_notification
from model_hosting.providers.base import (
    CloudProvider,
    CreateInstanceParams,
    GPUOffer,
    ProviderError,
)
from model_hosting.providers.vast import strip_vast_ssh_noise
from model_hosting.proxy.telemetry import StreamMetrics, record_request_log
from model_hosting.recipes import RecipeRegistry, build_onstart_script
from model_hosting.tunnel import SSHTunnelManager

logger = logging.getLogger(__name__)

ACTIVE_STATUSES = {"launching", "starting", "downloading", "ready"}


class InstanceManager:
    """Coordinates cloud GPU instances across providers, tunnels, health, telemetry, and guardrails."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        recipes: RecipeRegistry,
        provider: CloudProvider,
        providers: dict[str, CloudProvider] | None = None,
        tunnels: SSHTunnelManager | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.recipes = recipes
        self.provider = provider
        self.providers: dict[str, CloudProvider] = dict(providers or {})
        self.providers.setdefault(provider.name, provider)
        self.tunnels = tunnels or SSHTunnelManager(ssh_key_path=settings.ssh_key_path)
        self._bg_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._last_provider_sync = 0.0
        self._ssh_failures: dict[str, int] = {}
        self._cache_locks: dict[str, asyncio.Lock] = {}
        self._last_engine_hits: dict[str, int] = {}
        self._detached_tasks: set[asyncio.Task[Any]] = set()
        self._http = httpx.AsyncClient(timeout=5.0)

    def schedule_background(self, coro: Any) -> asyncio.Task[Any]:
        """Run a detached task immune to HTTP client disconnect cancellation, drained on close()."""
        task = asyncio.create_task(coro)
        self._detached_tasks.add(task)
        task.add_done_callback(self._detached_tasks.discard)
        return task

    def get_provider(self, name: str | None = None) -> CloudProvider:
        target = (name or self.provider.name).strip().lower()
        if target not in self.providers:
            raise ValueError(
                f"Unknown cloud provider '{target}'. Available: {', '.join(self.providers)}"
            )
        return self.providers[target]

    async def start(self) -> None:
        self._stop_event.clear()
        if self._bg_task is None or self._bg_task.done():
            self._bg_task = asyncio.create_task(self._monitor_loop(), name="instance-monitor")

    async def close(self) -> None:
        self._stop_event.set()
        if self._bg_task is not None:
            self._bg_task.cancel()
            try:
                await self._bg_task
            except asyncio.CancelledError:
                pass
            self._bg_task = None
        if self._detached_tasks:
            await asyncio.gather(*list(self._detached_tasks), return_exceptions=True)
            self._detached_tasks.clear()
        await self.tunnels.close_all()
        await self._http.aclose()

    # ---- Queries ----

    async def list_instances(self, include_destroyed: bool = False) -> list[dict[str, Any]]:
        rows = await self.db.list_instances(include_destroyed=include_destroyed)
        now = time.time()
        return [self._enrich_instance(row, now) for row in rows]

    async def get_instance(self, instance_id: str) -> dict[str, Any] | None:
        row = await self.db.get_instance(instance_id)
        if not row:
            return None
        return self._enrich_instance(row, time.time())

    def _enrich_instance(self, row: dict[str, Any], now: float) -> dict[str, Any]:
        item = dict(row)
        status = item["status"]
        accrued = float(item.get("accrued_cost_usd") or 0.0)
        if status in ACTIVE_STATUSES:
            delta_hrs = max(0.0, (now - float(item.get("last_billed_at") or now)) / 3600.0)
            accrued += delta_hrs * float(item.get("dph_total") or 0.0)
        item["estimated_cost_usd"] = round(accrued, 4)

        idle_mins = int(item.get("idle_timeout_minutes") or 0)
        if status == "ready" and idle_mins > 0:
            ref = float(
                item.get("last_request_at") or item.get("ready_at") or item.get("created_at") or now
            )
            idle_seconds = max(0.0, now - ref)
            remaining = max(0.0, idle_mins * 60.0 - idle_seconds)
            item["idle_seconds"] = round(idle_seconds, 1)
            item["idle_remaining_seconds"] = round(remaining, 1)
        else:
            item["idle_seconds"] = None
            item["idle_remaining_seconds"] = None

        item["backend_url"] = self.get_backend_base_url(item)
        item["tunnel_alive"] = self.tunnels.is_alive(item["id"])
        item["anthropic_native"] = bool(item.get("anthropic_native"))
        item["is_default"] = bool(item.get("is_default"))
        item["startup_stage"] = item.get("startup_stage") or self._infer_stage(item)
        q = int(item.get("prefix_cache_queries") or 0)
        h = int(item.get("prefix_cache_hits") or 0)
        if q > 0:
            item["prefix_cache_hit_rate_pct"] = round((h / q) * 100.0, 1)
        elif item.get("prefix_cache_hit_rate_pct") is not None:
            item["prefix_cache_hit_rate_pct"] = round(float(item["prefix_cache_hit_rate_pct"]), 1)
        else:
            item["prefix_cache_hit_rate_pct"] = None
        item["kv_cache_size_tokens"] = (
            int(item["kv_cache_size_tokens"])
            if item.get("kv_cache_size_tokens") is not None
            else None
        )
        actual_ctx = item.get("actual_context_length")
        item["actual_context_length"] = int(actual_ctx) if actual_ctx else None
        recipe = self.recipes.get(str(item.get("recipe_id") or ""))
        item["effective_context_length"] = item["actual_context_length"] or (
            recipe.context_length if recipe is not None else None
        )
        return item

    @staticmethod
    def _extract_max_model_len(payload: Any, served_model_name: str) -> int | None:
        """Extract the live max_model_len reported by vLLM or SGLang GET /v1/models."""
        if not isinstance(payload, dict):
            return None
        items = payload.get("data")
        if not isinstance(items, list) or not items:
            return None
        chosen: dict[str, Any] | None = None
        for entry in items:
            if isinstance(entry, dict) and entry.get("id") == served_model_name:
                chosen = entry
                break
        if chosen is None:
            chosen = next((e for e in items if isinstance(e, dict)), None)
        if not chosen:
            return None
        for key in ("max_model_len", "context_length", "max_context_len"):
            val = chosen.get(key)
            if isinstance(val, int | float) and int(val) > 0:
                return int(val)
        return None

    @staticmethod
    def _infer_stage(row: dict[str, Any]) -> str:
        st = row.get("status")
        if st == "ready":
            return "ready"
        if st == "stopped":
            return "stopped"
        if st == "destroyed":
            return "destroyed"
        if st == "launching":
            return "provisioning"
        if st == "starting":
            return "pulling_image"
        vmem = row.get("vmem_usage_gb")
        if vmem is not None and float(vmem) >= 1.0:
            return "loading_engine"
        return "downloading_weights"

    def get_backend_base_url(self, instance: dict[str, Any]) -> str | None:
        mode = instance.get("connection_mode", "ssh_tunnel")
        if mode == "direct" and instance.get("direct_url"):
            return str(instance["direct_url"]).rstrip("/")
        if instance.get("local_port") and self.tunnels.is_alive(str(instance.get("id") or "")):
            return f"http://127.0.0.1:{instance['local_port']}"
        if instance.get("direct_url"):
            return str(instance["direct_url"]).rstrip("/")
        if instance.get("local_port"):
            return f"http://127.0.0.1:{instance['local_port']}"
        return None

    # ---- Offers & Launch ----

    _REGION_COUNTRIES: dict[str, set[str]] = {
        "eu": {
            "AT",
            "BE",
            "BG",
            "CH",
            "CZ",
            "DE",
            "DK",
            "EE",
            "ES",
            "FI",
            "FR",
            "GB",
            "GR",
            "HR",
            "HU",
            "IE",
            "IS",
            "IT",
            "LT",
            "LU",
            "LV",
            "NL",
            "NO",
            "PL",
            "PT",
            "RO",
            "SE",
            "SI",
            "SK",
            "UK",
        },
        "na": {"US", "CA", "MX"},
        "us": {"US"},
        "apac": {"AU", "HK", "ID", "IN", "JP", "KR", "MY", "NZ", "PH", "SG", "TH", "TW", "VN"},
    }

    @classmethod
    def _offer_matches_region(cls, geolocation: str, region: str) -> bool:
        norm = region.strip().lower()
        if not norm or norm == "all":
            return True
        geo = (geolocation or "").strip()
        if not geo:
            return False
        codes = cls._REGION_COUNTRIES.get(norm)
        if codes is not None:
            parts = [p.strip().upper() for p in geo.replace("(", ",").replace(")", ",").split(",")]
            if any(p in codes for p in parts):
                return True
            if norm == "eu" and "europe" in geo.lower():
                return True
            if norm == "us" and "united states" in geo.lower():
                return True
            return bool(
                norm == "na" and ("united states" in geo.lower() or "canada" in geo.lower())
            )
        return norm in geo.lower()

    async def search_offers(
        self,
        recipe_id: str,
        *,
        provider_name: str | None = None,
        limit: int = 15,
        max_dph: float | None = None,
        verified_only: bool | None = None,
        region: str | None = None,
        region_mode: str = "prefer",
    ) -> list[GPUOffer]:
        recipe = self.recipes.get(recipe_id)
        if recipe is None:
            raise ValueError(f"Unknown recipe: {recipe_id}")
        prov = self.get_provider(provider_name)
        req = recipe.hardware.model_copy()
        if max_dph is not None:
            req.max_dph = max_dph
        if verified_only is not None:
            req.verified_only = verified_only
        blocked = await self.db.get_blocked_host_ids(prov.name)
        fetch_limit = max(limit * 3, 50) if (region and region.strip().lower() != "all") else limit
        offers = await prov.search_offers(req, limit=fetch_limit, blocked_host_ids=blocked)
        if region and region.strip().lower() not in ("", "all"):
            mode = (region_mode or "prefer").strip().lower()
            if mode == "only":
                offers = [o for o in offers if self._offer_matches_region(o.geolocation, region)]
            else:
                offers.sort(
                    key=lambda o: (
                        0 if self._offer_matches_region(o.geolocation, region) else 1,
                        o.score,
                        o.dph_total,
                    )
                )
        return offers[:limit]

    async def launch(
        self,
        recipe_id: str,
        *,
        provider_name: str | None = None,
        offer_id: str | None = None,
        idle_timeout_minutes: int | None = None,
        idle_action: str | None = None,
        max_spend_usd: float | None = None,
        connection_mode: str | None = None,
        disk_gb: float | None = None,
        make_default: bool = True,
    ) -> dict[str, Any]:
        recipe = self.recipes.get(recipe_id)
        if recipe is None:
            raise ValueError(f"Unknown recipe: {recipe_id}")

        prov = self.get_provider(provider_name)
        blocked = await self.db.get_blocked_host_ids(prov.name)
        selected_offer: GPUOffer | None = None
        offers = await prov.search_offers(recipe.hardware, limit=25, blocked_host_ids=blocked)
        if offer_id is not None:
            for offer in offers:
                if offer.offer_id == str(offer_id):
                    selected_offer = offer
                    break
            target_offer_id = str(offer_id)
        else:
            if not offers:
                raise ProviderError(
                    f"No available {prov.name} GPU offers match recipe '{recipe_id}' "
                    f"(min {recipe.hardware.min_vram_gb}GB VRAM, CC>={recipe.hardware.min_compute_capability}, "
                    f"host RAM>={recipe.hardware.min_host_ram_gb}GB)."
                )
            selected_offer = offers[0]
            target_offer_id = selected_offer.offer_id

        api_key = f"mh_{secrets.token_urlsafe(24)}"
        onstart = build_onstart_script(
            recipe=recipe,
            api_key=api_key,
            hf_token=self.settings.hf_token,
        )
        alloc_disk = float(disk_gb or recipe.hardware.min_disk_gb)
        label = f"mh:{recipe.id}"

        provider_instance_id = await prov.create_instance(
            CreateInstanceParams(
                offer_id=target_offer_id,
                image=recipe.image,
                disk_gb=alloc_disk,
                label=label,
                onstart=onstart,
                env=recipe.env,
                expose_port=recipe.port,
                num_gpus=recipe.hardware.num_gpus,
            )
        )

        now = time.time()
        instance_id = f"{prov.name}-{provider_instance_id}"
        timeout_mins = (
            self.settings.default_idle_timeout_minutes
            if idle_timeout_minutes is None
            else int(idle_timeout_minutes)
        )
        action = idle_action or self.settings.default_idle_action
        cap = max_spend_usd if max_spend_usd is not None else self.settings.default_max_spend_usd
        conn_mode = connection_mode or (
            "direct" if prov.name == "runpod" else self.settings.default_connection_mode
        )
        direct_url = (
            f"https://{provider_instance_id}-{recipe.port}.proxy.runpod.net"
            if prov.name == "runpod"
            else None
        )

        existing_active = [
            i for i in await self.db.list_instances() if i["status"] in ACTIVE_STATUSES
        ]
        should_be_default = make_default or len(existing_active) == 0

        record: dict[str, Any] = {
            "id": instance_id,
            "provider": prov.name,
            "provider_instance_id": provider_instance_id,
            "host_id": selected_offer.host_id if selected_offer else "",
            "recipe_id": recipe.id,
            "model_id": recipe.model_id,
            "served_model_name": recipe.effective_served_model_name,
            "engine": recipe.engine,
            "anthropic_native": 1 if recipe.anthropic_native else 0,
            "status": "launching",
            "status_detail": f"Provisioning container on {prov.name}...",
            "startup_stage": "provisioning",
            "gpu_name": selected_offer.gpu_name if selected_offer else "",
            "num_gpus": selected_offer.num_gpus if selected_offer else recipe.hardware.num_gpus,
            "dph_total": selected_offer.dph_total if selected_offer else 0.0,
            "disk_gb": alloc_disk,
            "connection_mode": conn_mode,
            "remote_port": recipe.port,
            "local_port": None,
            "direct_url": direct_url,
            "ssh_host": None,
            "ssh_port": None,
            "api_key": api_key,
            "idle_timeout_minutes": timeout_mins,
            "idle_action": action,
            "max_spend_usd": cap,
            "is_default": 0,
            "created_at": now,
            "ready_at": None,
            "last_request_at": None,
            "stopped_at": None,
            "destroyed_at": None,
            "accrued_cost_usd": 0.0,
            "last_billed_at": now,
            "vmem_total_gb": selected_offer.total_vram_gb if selected_offer else None,
            "ram_total_gb": selected_offer.host_ram_gb if selected_offer else None,
            "idle_warned": 0,
        }
        await self.db.upsert_instance(record)
        if should_be_default:
            await self.db.set_default_instance(instance_id)

        return (await self.get_instance(instance_id)) or record

    # ---- Manual Backend Registration ----

    async def register_custom_backend(
        self,
        *,
        name: str,
        base_url: str,
        served_model_name: str,
        api_key: str = "",
        anthropic_native: bool = True,
        make_default: bool = True,
    ) -> dict[str, Any]:
        now = time.time()
        instance_id = f"custom-{uuid.uuid4().hex[:8]}"
        record: dict[str, Any] = {
            "id": instance_id,
            "provider": "custom",
            "provider_instance_id": instance_id,
            "host_id": "",
            "recipe_id": name,
            "model_id": served_model_name,
            "served_model_name": served_model_name,
            "engine": "custom",
            "anthropic_native": 1 if anthropic_native else 0,
            "status": "ready",
            "status_detail": "Registered custom backend",
            "startup_stage": "ready",
            "gpu_name": "External",
            "num_gpus": 1,
            "dph_total": 0.0,
            "disk_gb": 0.0,
            "connection_mode": "direct",
            "remote_port": 8000,
            "local_port": None,
            "direct_url": base_url.rstrip("/"),
            "ssh_host": None,
            "ssh_port": None,
            "api_key": api_key,
            "idle_timeout_minutes": 0,
            "idle_action": "stop",
            "max_spend_usd": None,
            "is_default": 0,
            "created_at": now,
            "ready_at": now,
            "last_request_at": now,
            "stopped_at": None,
            "destroyed_at": None,
            "accrued_cost_usd": 0.0,
            "last_billed_at": now,
            "idle_warned": 0,
        }
        await self.db.upsert_instance(record)
        if make_default:
            await self.db.set_default_instance(instance_id)
        return (await self.get_instance(instance_id)) or record

    # ---- Lifecycle Controls ----

    async def _accrue_spend(self, row: dict[str, Any], now: float) -> float:
        accrued = float(row.get("accrued_cost_usd") or 0.0)
        if row["status"] in ACTIVE_STATUSES:
            delta_hrs = max(0.0, (now - float(row.get("last_billed_at") or now)) / 3600.0)
            accrued += delta_hrs * float(row.get("dph_total") or 0.0)
        return accrued

    async def stop_instance(
        self, instance_id: str, reason: str = "Stopped by user"
    ) -> dict[str, Any]:
        row = await self.db.get_instance(instance_id)
        if not row:
            raise ValueError(f"Instance not found: {instance_id}")
        now = time.time()
        accrued = await self._accrue_spend(row, now)
        if row["provider"] in self.providers:
            await self.providers[row["provider"]].stop_instance(row["provider_instance_id"])
        await self.tunnels.close_tunnel(instance_id)
        await self.db.update_instance(
            instance_id,
            status="stopped",
            startup_stage="stopped",
            status_detail=reason,
            stopped_at=now,
            accrued_cost_usd=accrued,
            last_billed_at=now,
            local_port=None,
        )
        return (await self.get_instance(instance_id)) or row

    async def start_instance(self, instance_id: str) -> dict[str, Any]:
        row = await self.db.get_instance(instance_id)
        if not row:
            raise ValueError(f"Instance not found: {instance_id}")
        now = time.time()
        if row["provider"] in self.providers:
            await self.providers[row["provider"]].start_instance(row["provider_instance_id"])
        await self.db.update_instance(
            instance_id,
            status="starting",
            startup_stage="pulling_image",
            status_detail=f"Resuming instance on {row['provider']}...",
            stopped_at=None,
            ready_at=None,
            last_billed_at=now,
            idle_warned=0,
        )
        return (await self.get_instance(instance_id)) or row

    async def destroy_instance(
        self, instance_id: str, reason: str = "Destroyed by user"
    ) -> dict[str, Any]:
        row = await self.db.get_instance(instance_id)
        if not row:
            raise ValueError(f"Instance not found: {instance_id}")
        now = time.time()
        accrued = await self._accrue_spend(row, now)
        if row["provider"] in self.providers:
            try:
                await self.providers[row["provider"]].destroy_instance(row["provider_instance_id"])
            except ProviderError as exc:
                if exc.status_code != 404:
                    raise
        await self.tunnels.close_tunnel(instance_id)
        await self.db.update_instance(
            instance_id,
            status="destroyed",
            startup_stage="destroyed",
            status_detail=reason,
            destroyed_at=now,
            accrued_cost_usd=accrued,
            last_billed_at=now,
            is_default=0,
            local_port=None,
        )
        return (await self.get_instance(instance_id)) or row

    async def update_idle_config(
        self,
        instance_id: str,
        idle_timeout_minutes: int,
        idle_action: str,
        max_spend_usd: float | None = None,
        update_max_spend: bool = False,
    ) -> dict[str, Any]:
        row = await self.db.get_instance(instance_id)
        if not row:
            raise ValueError(f"Instance not found: {instance_id}")
        if idle_action not in ("destroy", "stop"):
            raise ValueError("idle_action must be 'destroy' or 'stop'")
        updates: dict[str, Any] = {
            "idle_timeout_minutes": max(0, int(idle_timeout_minutes)),
            "idle_action": idle_action,
            "idle_warned": 0,
        }
        if update_max_spend:
            updates["max_spend_usd"] = (
                max_spend_usd if (max_spend_usd and max_spend_usd > 0) else None
            )
        await self.db.update_instance(instance_id, **updates)
        return (await self.get_instance(instance_id)) or row

    async def set_default(self, instance_id: str) -> dict[str, Any]:
        row = await self.db.get_instance(instance_id)
        if not row:
            raise ValueError(f"Instance not found: {instance_id}")
        await self.db.set_default_instance(instance_id)
        return (await self.get_instance(instance_id)) or row

    async def get_logs(self, instance_id: str, tail: int = 200, filter_noise: bool = True) -> str:
        row = await self.db.get_instance(instance_id)
        if not row:
            raise ValueError(f"Instance not found: {instance_id}")

        if (
            row.get("ssh_host")
            and row.get("ssh_port")
            and row["status"] in ACTIVE_STATUSES
            and self.tunnels.is_alive(instance_id)
        ):
            ssh_log = await self.tunnels.tail_remote_log(
                str(row["ssh_host"]),
                int(row["ssh_port"]),
                tail=tail,
            )
            if ssh_log:
                return ssh_log

        if row["provider"] in self.providers:
            raw = await self.providers[row["provider"]].fetch_logs(
                row["provider_instance_id"], tail=tail
            )
            if filter_noise and row["provider"] == "vast":
                return strip_vast_ssh_noise(raw)
            return raw
        return "No logs available for this backend."

    # ---- 1-Click Live Benchmark ----

    async def benchmark_instance(self, instance_id: str) -> dict[str, Any]:
        inst = await self.get_instance(instance_id)
        if not inst:
            raise ValueError(f"Instance not found: {instance_id}")
        base_url = inst.get("backend_url")
        if inst["status"] != "ready" or not base_url:
            raise ValueError("Instance must be in 'ready' state to run a benchmark")

        started_at = time.perf_counter()
        sm = StreamMetrics(started_at=started_at)
        model_name = str(inst["served_model_name"])
        payload = {
            "model": model_name,
            "max_tokens": 96,
            "temperature": 0.2,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [
                {
                    "role": "user",
                    "content": "Write a 2-sentence summary of why sparse Mixture-of-Experts models are fast to decode.",
                }
            ],
        }
        headers = {"Content-Type": "application/json"}
        if inst.get("api_key"):
            headers["Authorization"] = f"Bearer {inst['api_key']}"

        status_code = 200
        async with (
            httpx.AsyncClient(timeout=60.0) as client,
            client.stream(
                "POST", f"{base_url}/v1/chat/completions", json=payload, headers=headers
            ) as resp,
        ):
            status_code = resp.status_code
            if status_code >= 400:
                sm.error = (await resp.aread()).decode("utf-8", errors="replace")[:500]
            else:
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        chunk_str = line[5:].strip()
                        if chunk_str and chunk_str != "[DONE]":
                            try:
                                obj = json.loads(chunk_str)
                                if isinstance(obj, dict):
                                    sm.observe_openai_chunk(obj)
                            except json.JSONDecodeError:
                                pass

        finished_at = time.perf_counter()
        latency_ms = round((finished_at - started_at) * 1000.0, 1)
        ttft_ms = (
            round((sm.first_token_at - started_at) * 1000.0, 1)
            if sm.first_token_at is not None
            else None
        )
        tok_s: float | None = None
        if sm.completion_tokens > 0:
            decode_s = (
                (finished_at - sm.first_token_at)
                if sm.first_token_at is not None and (finished_at - sm.first_token_at) > 0.01
                else (finished_at - started_at)
            )
            if decode_s > 0:
                tok_s = round(sm.completion_tokens / decode_s, 1)

        await self.touch_activity(instance_id)
        await record_request_log(
            self.db,
            instance_id=instance_id,
            recipe_id=inst["recipe_id"],
            protocol="openai",
            endpoint="/v1/chat/completions",
            requested_model=model_name,
            resolved_model=model_name,
            stream=True,
            status_code=status_code,
            started_at=started_at,
            first_token_at=sm.first_token_at,
            prompt_tokens=sm.prompt_tokens,
            completion_tokens=sm.completion_tokens,
            cached_tokens=sm.cached_tokens,
            tool_calls_count=sm.tool_calls_count,
            error=sm.error,
            request_body=payload,
            response_body=sm.build_summary_response(),
        )

        return {
            "ok": status_code < 400 and sm.error is None,
            "status_code": status_code,
            "ttft_ms": ttft_ms,
            "latency_ms": latency_ms,
            "tokens_per_sec": tok_s,
            "prompt_tokens": sm.prompt_tokens,
            "completion_tokens": sm.completion_tokens,
            "reasoning_detected": bool(sm.thinking_parts),
            "sample_text": ("".join(sm.text_parts) or "".join(sm.thinking_parts))[:400],
            "error": sm.error,
        }

    # ---- Routing for Proxy ----

    async def resolve_backend(self, requested_model: str | None) -> dict[str, Any] | None:
        instances = await self.list_instances(include_destroyed=False)
        ready = [i for i in instances if i["status"] == "ready" and i.get("backend_url")]
        if not ready:
            return None

        req = (requested_model or "").strip().lower()
        if req in ("", "default", "active", "auto"):
            for inst in ready:
                if inst.get("is_default"):
                    return inst
            return ready[0]

        for inst in ready:
            candidates = {
                str(inst.get("served_model_name") or "").lower(),
                str(inst.get("recipe_id") or "").lower(),
                str(inst.get("model_id") or "").lower(),
                str(inst.get("id") or "").lower(),
            }
            if req in candidates:
                return inst

        fallback = await self.db.get_setting("route_unknown_models_to_default", True)
        if fallback:
            for inst in ready:
                if inst.get("is_default"):
                    return inst
            return ready[0]
        return None

    async def touch_activity(self, instance_id: str) -> None:
        await self.db.touch_instance_activity(instance_id)

    async def refresh_engine_metrics(
        self, instance_id: str, base_url: str, api_key: str = ""
    ) -> None:
        """Scrape vLLM / SGLang /metrics for live prefix cache, KV cache, and spec-decode stats."""
        snap = await fetch_vllm_metrics(self._http, base_url, api_key=api_key, timeout=2.0)
        if snap is None:
            return
        updates: dict[str, Any] = {
            "prefix_cache_queries": snap.prefix_cache_queries,
            "prefix_cache_hits": snap.prefix_cache_hits,
        }
        if snap.prefix_cache_hit_rate_pct is not None:
            updates["prefix_cache_hit_rate_pct"] = round(snap.prefix_cache_hit_rate_pct, 1)
        if snap.kv_cache_usage_pct is not None:
            updates["kv_cache_usage_pct"] = snap.kv_cache_usage_pct
        if snap.kv_cache_size_tokens is not None:
            updates["kv_cache_size_tokens"] = snap.kv_cache_size_tokens
        if snap.spec_decode_accept_rate is not None:
            updates["spec_decode_accept_rate"] = snap.spec_decode_accept_rate
        await self.db.update_instance(instance_id, **updates)
        self._last_engine_hits.setdefault(instance_id, snap.prefix_cache_hits)

    async def capture_request_cached_tokens(self, instance_id: str, prompt_tokens: int) -> int:
        """Detect per-request cached tokens via vLLM Prometheus prefix_cache_hits delta
        when the inference frontend (e.g. vllm-frontend-rs) omits prompt_tokens_details."""
        if prompt_tokens <= 0:
            return 0
        lock = self._cache_locks.setdefault(instance_id, asyncio.Lock())
        async with lock:
            inst = await self.get_instance(instance_id)
            if not inst or not inst.get("backend_url") or inst.get("engine") == "custom":
                return 0
            prev_hits = self._last_engine_hits.get(
                instance_id, int(inst.get("prefix_cache_hits") or 0)
            )
            snap = await fetch_vllm_metrics(
                self._http,
                str(inst["backend_url"]),
                api_key=str(inst.get("api_key") or ""),
                timeout=2.0,
            )
            if snap is None:
                return 0
            updates: dict[str, Any] = {
                "prefix_cache_queries": snap.prefix_cache_queries,
                "prefix_cache_hits": snap.prefix_cache_hits,
            }
            if snap.prefix_cache_hit_rate_pct is not None:
                updates["prefix_cache_hit_rate_pct"] = round(snap.prefix_cache_hit_rate_pct, 1)
            if snap.kv_cache_usage_pct is not None:
                updates["kv_cache_usage_pct"] = snap.kv_cache_usage_pct
            if snap.kv_cache_size_tokens is not None:
                updates["kv_cache_size_tokens"] = snap.kv_cache_size_tokens
            if snap.spec_decode_accept_rate is not None:
                updates["spec_decode_accept_rate"] = snap.spec_decode_accept_rate
            await self.db.update_instance(instance_id, **updates)

            self._last_engine_hits[instance_id] = snap.prefix_cache_hits
            if prev_hits == 0 and snap.prefix_cache_hits > prompt_tokens * 2:
                # First scrape on an already-warm server: don't attribute historical hits to one request
                return 0
            delta = snap.prefix_cache_hits - prev_hits
            if delta <= 0:
                return 0
            return min(int(delta), int(prompt_tokens))

    # ---- Background Monitor Loop ----

    async def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.sync_and_check_once()
            except Exception as exc:
                logger.warning("Monitor loop tick error: %s", exc)
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=float(self.settings.health_interval_seconds),
                )
            except TimeoutError:
                pass

    async def sync_and_check_once(self, force_provider_sync: bool = False) -> None:
        now = time.time()
        rows = await self.db.list_instances(include_destroyed=False)
        if not rows:
            return

        # 1. Sync with each active cloud provider
        if force_provider_sync or (
            now - self._last_provider_sync >= self.settings.sync_interval_seconds
        ):
            self._last_provider_sync = now
            providers_in_use = {r["provider"] for r in rows if r["provider"] in self.providers}
            for prov_name in providers_in_use:
                prov = self.providers[prov_name]
                try:
                    remote_list = await prov.list_instances()
                    remote_by_id = {r.provider_instance_id: r for r in remote_list}
                    for row in rows:
                        if row["provider"] != prov_name:
                            continue
                        remote = remote_by_id.get(row["provider_instance_id"])
                        if remote is None:
                            accrued = await self._accrue_spend(row, now)
                            await self.tunnels.close_tunnel(row["id"])
                            await self.db.update_instance(
                                row["id"],
                                status="destroyed",
                                startup_stage="destroyed",
                                status_detail=f"Instance no longer exists on {prov_name}",
                                destroyed_at=now,
                                accrued_cost_usd=accrued,
                                last_billed_at=now,
                                is_default=0,
                                local_port=None,
                            )
                            continue

                        updates: dict[str, Any] = {
                            "gpu_name": remote.gpu_name or row["gpu_name"],
                            "num_gpus": remote.num_gpus or row["num_gpus"],
                            "dph_total": remote.dph_total or row["dph_total"],
                            "ssh_host": remote.ssh_host,
                            "ssh_port": remote.ssh_port,
                        }
                        if remote.host_id:
                            updates["host_id"] = remote.host_id
                        if remote.direct_url:
                            updates["direct_url"] = remote.direct_url
                        elif remote.public_ipaddr and remote.direct_port:
                            updates["direct_url"] = (
                                f"http://{remote.public_ipaddr}:{remote.direct_port}"
                            )

                        for t_field in (
                            "gpu_util",
                            "gpu_temp",
                            "vmem_usage_gb",
                            "vmem_total_gb",
                            "cpu_util",
                            "ram_usage_gb",
                            "ram_total_gb",
                        ):
                            val = getattr(remote, t_field, None)
                            if val is not None:
                                updates[t_field] = val

                        actual = remote.actual_status.lower()
                        if actual in ("exited", "stopped", "offline"):
                            if row["status"] != "stopped":
                                updates["status"] = "stopped"
                                updates["startup_stage"] = "stopped"
                                updates["status_detail"] = (
                                    remote.status_msg or f"{prov_name} status: {actual}"
                                )
                                updates["stopped_at"] = now
                                await self.tunnels.close_tunnel(row["id"])
                        elif actual in ("loading", "creating", "scheduling", ""):
                            if row["status"] != "ready":
                                updates["status"] = "starting"
                                updates["startup_stage"] = "pulling_image"
                                updates["status_detail"] = (
                                    remote.status_msg or f"Container {actual or 'booting'}..."
                                )
                        elif actual == "running":
                            if row["status"] in ("launching", "starting"):
                                updates["status"] = "downloading"
                                updates["status_detail"] = (
                                    "Container running; downloading weights & starting server..."
                                )
                            if row["status"] != "ready":
                                vmem = updates.get("vmem_usage_gb", row.get("vmem_usage_gb"))
                                updates["startup_stage"] = (
                                    "loading_engine"
                                    if (vmem is not None and float(vmem) >= 1.0)
                                    else "downloading_weights"
                                )

                        await self.db.update_instance(row["id"], **updates)
                except ProviderError as exc:
                    logger.debug("Provider sync skipped/failed for %s: %s", prov_name, exc)

        # Refresh rows after provider sync
        rows = await self.db.list_instances(include_destroyed=False)
        for row in rows:
            status = row["status"]
            # 2. Accrue spend & enforce hard spend cap
            if status in ACTIVE_STATUSES:
                accrued = await self._accrue_spend(row, now)
                await self.db.update_instance(
                    row["id"], accrued_cost_usd=accrued, last_billed_at=now
                )
                cap = row.get("max_spend_usd")
                if cap is not None and float(cap) > 0 and accrued >= float(cap):
                    reason = f"Spend cap ${float(cap):.2f} reached (${accrued:.2f}); auto-destroyed"
                    logger.warning("Instance %s hit spend cap: %s", row["id"], reason)
                    await self.destroy_instance(row["id"], reason=reason)
                    await send_desktop_notification(
                        "Model Hosting · Spend Cap Reached",
                        f"{row['served_model_name']} ({row['id']}) auto-destroyed at ${accrued:.2f}",
                        enabled=self.settings.notifications_enabled,
                    )
                    continue

            # 3. Maintain connectivity & probe /v1/models
            if status in ("downloading", "ready") and row["provider"] != "custom":
                await self._ensure_connectivity_and_health(row, now)

            # 4. Enforce idle auto-shutdown & 5-minute warning
            await self._check_idle_timeout(row["id"], now)

    async def _ensure_connectivity_and_health(self, row: dict[str, Any], now: float) -> None:
        instance_id = row["id"]
        mode = row.get("connection_mode", "ssh_tunnel")
        base_url: str | None = None

        if mode == "ssh_tunnel":
            if row.get("ssh_host") and row.get("ssh_port"):
                try:
                    local_port = await self.tunnels.ensure_tunnel(
                        instance_id=instance_id,
                        ssh_host=str(row["ssh_host"]),
                        ssh_port=int(row["ssh_port"]),
                        remote_port=int(row["remote_port"]),
                        preferred_local_port=row.get("local_port"),
                    )
                    if local_port != row.get("local_port"):
                        await self.db.update_instance(instance_id, local_port=local_port)
                    self._ssh_failures.pop(instance_id, None)
                    base_url = f"http://127.0.0.1:{local_port}"
                except Exception as exc:
                    fails = self._ssh_failures.get(instance_id, 0) + 1
                    self._ssh_failures[instance_id] = fails
                    if row.get("direct_url"):
                        base_url = str(row["direct_url"]).rstrip("/")
                        if fails >= 3:
                            self._ssh_failures.pop(instance_id, None)
                            await self.db.update_instance(
                                instance_id,
                                connection_mode="direct",
                                status_detail="SSH failed 3× on host; switched to authenticated direct port",
                            )
                        else:
                            await self.db.update_instance(
                                instance_id,
                                status_detail=f"SSH tunnel retry {fails}/3; probing direct port...",
                            )
                    else:
                        await self.db.update_instance(
                            instance_id,
                            status_detail=f"SSH tunnel connecting... ({exc})",
                        )
                        return
        elif row.get("direct_url"):
            base_url = str(row["direct_url"]).rstrip("/")

        if not base_url:
            return

        headers = {}
        if row.get("api_key"):
            headers["Authorization"] = f"Bearer {row['api_key']}"

        candidates: list[tuple[str, str]] = [(base_url, mode)]
        direct_url = str(row.get("direct_url") or "").rstrip("/")
        if direct_url and direct_url != base_url:
            candidates.append((direct_url, "direct"))

        was_ready = row["status"] == "ready"
        for probe_url, probe_mode in candidates:
            try:
                resp = await self._http.get(f"{probe_url}/v1/models", headers=headers, timeout=3.5)
                if resp.status_code == 200:
                    updates: dict[str, Any] = {
                        "status": "ready",
                        "startup_stage": "ready",
                        "status_detail": "Healthy and serving requests",
                    }
                    try:
                        live_ctx = self._extract_max_model_len(
                            resp.json(), str(row.get("served_model_name") or "")
                        )
                        if live_ctx and live_ctx != row.get("actual_context_length"):
                            updates["actual_context_length"] = live_ctx
                    except Exception:
                        pass
                    if probe_mode == "direct" and mode != "direct":
                        await self.tunnels.close_tunnel(instance_id)
                        updates["connection_mode"] = "direct"
                        updates["local_port"] = None
                        updates["status_detail"] = (
                            "Healthy and serving via authenticated direct port"
                        )
                    if not row.get("ready_at"):
                        updates["ready_at"] = now
                    if not row.get("last_request_at"):
                        updates["last_request_at"] = now
                    await self.db.update_instance(instance_id, **updates)
                    await self.refresh_engine_metrics(
                        instance_id, probe_url, api_key=str(row.get("api_key") or "")
                    )
                    if not was_ready:
                        await send_desktop_notification(
                            "Model Hosting · GPU Ready",
                            f"{row['served_model_name']} is live on {row['num_gpus']}× {row['gpu_name']} (${row['dph_total']:.2f}/hr)",
                            subtitle="Run: mh run kolega-code",
                            enabled=self.settings.notifications_enabled,
                        )
                    return
            except Exception:
                continue

        if was_ready:
            await self.db.update_instance(
                instance_id,
                status="downloading",
                startup_stage="loading_engine",
                status_detail="Model endpoint temporarily unreachable; reconnecting...",
            )

    async def _check_idle_timeout(self, instance_id: str, now: float) -> None:
        row = await self.db.get_instance(instance_id)
        if not row or row["status"] != "ready":
            return
        idle_mins = int(row.get("idle_timeout_minutes") or 0)
        if idle_mins <= 0:
            return
        ref = float(
            row.get("last_request_at") or row.get("ready_at") or row.get("created_at") or now
        )
        elapsed = now - ref
        remaining = idle_mins * 60.0 - elapsed
        action = row.get("idle_action") or "destroy"

        # 5-minute desktop notification warning before auto-shutdown
        if 0 < remaining <= 300 and not row.get("idle_warned") and idle_mins > 5:
            await self.db.update_instance(instance_id, idle_warned=1)
            await send_desktop_notification(
                "Model Hosting · Idle Shutdown Soon",
                f"{row['served_model_name']} will auto-{action} in ~{max(1, int(remaining // 60))} min if idle.",
                enabled=self.settings.notifications_enabled,
            )

        if elapsed < idle_mins * 60.0:
            return

        reason = f"Idle auto-{action} after {idle_mins}m of inactivity"
        logger.warning(
            "Instance %s reached idle timeout (%dm); executing %s", instance_id, idle_mins, action
        )
        try:
            if action == "stop":
                await self.stop_instance(instance_id, reason=reason)
            else:
                await self.destroy_instance(instance_id, reason=reason)
            await send_desktop_notification(
                f"Model Hosting · Auto-{action.title()}ed",
                f"{row['served_model_name']} ({instance_id}) was {action}ed after {idle_mins}m idle.",
                enabled=self.settings.notifications_enabled,
            )
        except Exception as exc:
            logger.error("Failed idle auto-%s for %s: %s", action, instance_id, exc)
