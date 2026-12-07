"""Management REST API routes powering both the web dashboard and the `mh` CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from model_hosting.config import Settings
from model_hosting.db import Database
from model_hosting.manager import InstanceManager
from model_hosting.providers.base import ProviderError
from model_hosting.providers.vast import VastProvider
from model_hosting.recipes import Recipe, RecipeRegistry
from model_hosting.verifier import run_live_verification, run_preflight


def find_local_ssh_public_key(ssh_key_path: str = "") -> tuple[Path, str] | None:
    candidates: list[Path] = []
    if ssh_key_path:
        p = Path(ssh_key_path).expanduser()
        candidates.append(p if p.suffix == ".pub" else Path(f"{p}.pub"))
    ssh_dir = Path.home() / ".ssh"
    for name in ("id_ed25519.pub", "id_rsa.pub", "id_ecdsa.pub"):
        candidates.append(ssh_dir / name)
    for path in candidates:
        try:
            if path.is_file():
                content = path.read_text(encoding="utf-8").strip()
                if content:
                    return path, content
        except PermissionError:
            continue
    return None


class AddSSHKeyRequest(BaseModel):
    ssh_key: str | None = None


class LaunchRequest(BaseModel):
    recipe_id: str
    provider: str = "vast"
    offer_id: str | None = None
    idle_timeout_minutes: int | None = Field(default=None, ge=0)
    idle_action: Literal["destroy", "stop"] | None = None
    max_spend_usd: float | None = Field(default=None, gt=0)
    connection_mode: Literal["ssh_tunnel", "direct"] | None = None
    disk_gb: float | None = Field(default=None, gt=10)
    make_default: bool = True


class RegisterCustomBackendRequest(BaseModel):
    name: str
    base_url: str
    served_model_name: str
    api_key: str = ""
    anthropic_native: bool = True
    make_default: bool = True


class IdleUpdateRequest(BaseModel):
    idle_timeout_minutes: int = Field(ge=0)
    idle_action: Literal["destroy", "stop"] = "destroy"
    max_spend_usd: float | None = Field(default=None, ge=0)
    update_max_spend: bool = False


class BlockHostRequest(BaseModel):
    provider: str = "vast"
    host_id: str
    reason: str = ""


class SettingsUpdateRequest(BaseModel):
    route_unknown_models_to_default: bool | None = None


def create_api_router(
    settings: Settings,
    db: Database,
    recipes: RecipeRegistry,
    manager: InstanceManager,
) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["management"])

    @router.get("/health")
    async def health() -> dict[str, Any]:
        instances = await manager.list_instances(include_destroyed=False)
        ready = [i for i in instances if i["status"] == "ready"]
        active = [
            i for i in instances if i["status"] in ("launching", "starting", "downloading", "ready")
        ]
        default_inst = next((i for i in ready if i.get("is_default")), ready[0] if ready else None)
        default_recipe = (
            recipes.get(str(default_inst.get("recipe_id") or "")) if default_inst else None
        )
        return {
            "status": "ok",
            "vast_configured": bool(settings.vast_api_key),
            "runpod_configured": bool(settings.runpod_api_key),
            "hf_token_configured": bool(settings.hf_token),
            "providers": list(manager.providers.keys()),
            "proxy_openai_url": f"{settings.base_url}/v1",
            "proxy_anthropic_url": settings.base_url,
            "active_instances": len(active),
            "ready_instances": len(ready),
            "default_model": default_inst["served_model_name"] if default_inst else None,
            "default_context_length": (
                default_inst.get("effective_context_length") if default_inst else None
            ),
            "default_actual_context_length": (
                default_inst.get("actual_context_length") if default_inst else None
            ),
            "default_vision": default_recipe.vision if default_recipe is not None else None,
            "default_idle_timeout_minutes": settings.default_idle_timeout_minutes,
            "default_idle_action": settings.default_idle_action,
            "default_max_spend_usd": settings.default_max_spend_usd,
            "notifications_enabled": settings.notifications_enabled,
        }

    @router.get("/account")
    async def account_status(provider: str = Query(default="vast")) -> dict[str, Any]:
        if provider == "vast" and not settings.vast_api_key:
            return {
                "provider": "vast",
                "connected": False,
                "error": "VAST_API_KEY is not set in .env",
            }
        if provider == "runpod" and not settings.runpod_api_key:
            return {
                "provider": "runpod",
                "connected": False,
                "error": "RUNPOD_API_KEY is not set in .env",
            }
        try:
            prov = manager.get_provider(provider)
            return await prov.check_account()
        except (ValueError, ProviderError) as exc:
            return {"provider": provider, "connected": False, "error": str(exc)}

    @router.get("/providers")
    async def providers_status() -> dict[str, Any]:
        results: dict[str, Any] = {}
        for name, prov in manager.providers.items():
            if name == "vast" and not settings.vast_api_key:
                results[name] = {"provider": name, "connected": False, "configured": False}
                continue
            if name == "runpod" and not settings.runpod_api_key:
                results[name] = {"provider": name, "connected": False, "configured": False}
                continue
            try:
                info = await prov.check_account()
                results[name] = {**info, "configured": True}
            except ProviderError as exc:
                results[name] = {
                    "provider": name,
                    "connected": False,
                    "configured": True,
                    "error": str(exc),
                }
        return {"providers": results}

    @router.post("/account/ssh-key")
    async def add_account_ssh_key(req: AddSSHKeyRequest | None = None) -> dict[str, Any]:
        prov = manager.providers.get("vast")
        if not isinstance(prov, VastProvider):
            raise HTTPException(status_code=400, detail="SSH key upload is only supported for Vast")
        key_text = (req.ssh_key or "").strip() if req else ""
        source = "manual"
        if not key_text:
            found = find_local_ssh_public_key(settings.ssh_key_path)
            if not found:
                raise HTTPException(
                    status_code=404,
                    detail="No local SSH public key found in ~/.ssh/id_ed25519.pub (or id_rsa.pub). Generate one with `ssh-keygen -t ed25519` or run `mh ssh-setup --generate`.",
                )
            path, key_text = found
            source = str(path)
        try:
            result = await prov.add_ssh_key(key_text)
            acct = await prov.check_account()
            return {"source": source, **result, "account": acct}
        except ProviderError as exc:
            raise HTTPException(status_code=exc.status_code or 502, detail=str(exc)) from exc

    # ---- Recipes CRUD & Offers ----

    @router.get("/recipes")
    async def list_recipes() -> dict[str, Any]:
        items = recipes.list_recipes()
        latest_verifications = await db.get_latest_recipe_verifications()
        out = []
        for r in items:
            d = r.model_dump()
            d["latest_verification"] = latest_verifications.get(r.id)
            out.append(d)
        return {"recipes": out}

    @router.post("/recipes/{recipe_id}/check")
    async def check_recipe_preflight(
        recipe_id: str,
        check_offers: bool = Query(default=True),
        provider: str = Query(default="vast"),
        region: str | None = Query(default=None),
        region_mode: Literal["prefer", "only"] = Query(default="prefer"),
        only: str | None = Query(default=None),
    ) -> dict[str, Any]:
        recipe = recipes.get(recipe_id)
        if recipe is None:
            raise HTTPException(status_code=404, detail=f"Recipe not found: {recipe_id}")
        only_set = {s.strip() for s in only.split(",") if s.strip()} if only else None
        report = await run_preflight(
            recipe,
            settings,
            manager=manager,
            check_offers=check_offers,
            provider=provider,
            region=region,
            region_mode=region_mode,
            only=only_set,
        )
        return report.model_dump()

    @router.get("/recipes/{recipe_id}/verifications")
    async def list_recipe_verifications(
        recipe_id: str, limit: int = Query(default=10, ge=1, le=50)
    ) -> dict[str, Any]:
        rows = await db.list_recipe_verifications(recipe_id=recipe_id, limit=limit)
        return {"recipe_id": recipe_id, "verifications": rows}

    @router.post("/recipes")
    async def save_recipe(recipe: Recipe) -> dict[str, Any]:
        try:
            path = recipes.save_recipe(recipe)
            saved = recipes.get(path.stem) or recipe
            return {"recipe": saved.model_dump(), "path": str(path)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/recipes/{recipe_id}")
    async def delete_recipe(recipe_id: str) -> dict[str, Any]:
        deleted = recipes.delete_recipe(recipe_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Recipe not found: {recipe_id}")
        return {"deleted": recipe_id}

    @router.get("/recipes/{recipe_id}/offers")
    async def search_recipe_offers(
        recipe_id: str,
        provider: str = Query(default="vast"),
        limit: int = Query(default=20, ge=1, le=50),
        max_dph: float | None = Query(default=None, gt=0),
        verified_only: bool | None = Query(default=None),
        region: str | None = Query(default=None),
        region_mode: Literal["prefer", "only"] = Query(default="prefer"),
    ) -> dict[str, Any]:
        try:
            offers = await manager.search_offers(
                recipe_id,
                provider_name=provider,
                limit=limit,
                max_dph=max_dph,
                verified_only=verified_only,
                region=region,
                region_mode=region_mode,
            )
            return {
                "recipe_id": recipe_id,
                "provider": provider,
                "offers": [o.model_dump() for o in offers],
            }
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=exc.status_code or 502, detail=str(exc)) from exc

    # ---- Blocked Hosts ----

    @router.get("/blocked-hosts")
    async def list_blocked_hosts(provider: str | None = None) -> dict[str, Any]:
        return {"blocked_hosts": await db.list_blocked_hosts(provider=provider)}

    @router.post("/blocked-hosts")
    async def block_host(req: BlockHostRequest) -> dict[str, Any]:
        if not req.host_id.strip():
            raise HTTPException(status_code=400, detail="host_id is required")
        await db.block_host(req.provider, req.host_id.strip(), req.reason.strip())
        return {"blocked_hosts": await db.list_blocked_hosts()}

    @router.delete("/blocked-hosts/{provider}/{host_id}")
    async def unblock_host(provider: str, host_id: str) -> dict[str, Any]:
        deleted = await db.unblock_host(provider, host_id)
        return {"deleted": deleted, "blocked_hosts": await db.list_blocked_hosts()}

    # ---- Instances ----

    @router.get("/instances")
    async def list_instances(include_destroyed: bool = False) -> dict[str, Any]:
        items = await manager.list_instances(include_destroyed=include_destroyed)
        return {"instances": items}

    @router.post("/instances/sync")
    async def sync_instances() -> dict[str, Any]:
        await manager.sync_and_check_once(force_provider_sync=True)
        return {"instances": await manager.list_instances(include_destroyed=False)}

    @router.post("/instances/launch")
    async def launch_instance(req: LaunchRequest) -> dict[str, Any]:
        try:
            inst = await manager.launch(
                req.recipe_id,
                provider_name=req.provider,
                offer_id=req.offer_id,
                idle_timeout_minutes=req.idle_timeout_minutes,
                idle_action=req.idle_action,
                max_spend_usd=req.max_spend_usd,
                connection_mode=req.connection_mode,
                disk_gb=req.disk_gb,
                make_default=req.make_default,
            )
            return {"instance": inst}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=exc.status_code or 502, detail=str(exc)) from exc

    @router.post("/instances/register-custom")
    async def register_custom(req: RegisterCustomBackendRequest) -> dict[str, Any]:
        inst = await manager.register_custom_backend(
            name=req.name,
            base_url=req.base_url,
            served_model_name=req.served_model_name,
            api_key=req.api_key,
            anthropic_native=req.anthropic_native,
            make_default=req.make_default,
        )
        return {"instance": inst}

    @router.post("/instances/{instance_id}/stop")
    async def stop_instance(instance_id: str) -> dict[str, Any]:
        try:
            inst = await manager.stop_instance(instance_id)
            return {"instance": inst}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=exc.status_code or 502, detail=str(exc)) from exc

    @router.post("/instances/{instance_id}/start")
    async def start_instance(instance_id: str) -> dict[str, Any]:
        try:
            inst = await manager.start_instance(instance_id)
            return {"instance": inst}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=exc.status_code or 502, detail=str(exc)) from exc

    @router.delete("/instances/{instance_id}")
    async def destroy_instance(instance_id: str) -> dict[str, Any]:
        try:
            inst = await manager.destroy_instance(instance_id)
            return {"instance": inst}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=exc.status_code or 502, detail=str(exc)) from exc

    @router.post("/instances/{instance_id}/default")
    async def set_default_instance(instance_id: str) -> dict[str, Any]:
        try:
            inst = await manager.set_default(instance_id)
            return {"instance": inst}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.patch("/instances/{instance_id}/idle")
    async def update_idle(instance_id: str, req: IdleUpdateRequest) -> dict[str, Any]:
        try:
            inst = await manager.update_idle_config(
                instance_id,
                idle_timeout_minutes=req.idle_timeout_minutes,
                idle_action=req.idle_action,
                max_spend_usd=req.max_spend_usd,
                update_max_spend=req.update_max_spend,
            )
            return {"instance": inst}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/instances/{instance_id}/benchmark")
    async def benchmark_instance(instance_id: str) -> dict[str, Any]:
        try:
            return await manager.benchmark_instance(instance_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Benchmark failed: {exc}") from exc

    @router.post("/instances/{instance_id}/verify")
    async def verify_instance(
        instance_id: str,
        only: str | None = Query(default=None),
    ) -> dict[str, Any]:
        inst = await manager.get_instance(instance_id)
        if inst is None:
            raise HTTPException(status_code=404, detail=f"Instance not found: {instance_id}")
        if inst.get("status") != "ready":
            raise HTTPException(
                status_code=400,
                detail=f"Instance {instance_id} is not ready (status={inst.get('status')}).",
            )
        recipe = recipes.get(str(inst.get("recipe_id") or ""))
        only_set = {s.strip() for s in only.split(",") if s.strip()} if only else None
        report = await run_live_verification(
            inst,
            recipe=recipe,
            proxy_base_url=settings.base_url,
            proxy_api_key=settings.proxy_api_key or "local",
            only=only_set,
        )
        if report.actual_context_length and report.actual_context_length != inst.get(
            "actual_context_length"
        ):
            await db.update_instance(
                instance_id, actual_context_length=report.actual_context_length
            )
        saved = await db.save_recipe_verification(report.model_dump())
        return saved

    @router.get("/instances/{instance_id}/logs")
    async def instance_logs(
        instance_id: str,
        tail: int = Query(default=250, ge=10, le=2000),
        filter_noise: bool = Query(default=True),
    ) -> dict[str, Any]:
        try:
            text = await manager.get_logs(instance_id, tail=tail, filter_noise=filter_noise)
            return {"instance_id": instance_id, "logs": text, "filter_noise": filter_noise}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=exc.status_code or 502, detail=str(exc)) from exc

    # ---- Requests & Metrics ----

    @router.get("/requests")
    async def list_requests(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        instance_id: str | None = None,
        protocol: str | None = None,
    ) -> dict[str, Any]:
        rows = await db.list_request_logs(
            limit=limit, offset=offset, instance_id=instance_id, protocol=protocol
        )
        return {"requests": rows}

    @router.get("/requests/{log_id}")
    async def get_request_detail(log_id: str) -> dict[str, Any]:
        row = await db.get_request_log(log_id)
        if not row:
            raise HTTPException(status_code=404, detail="Request log not found")
        return {"request": row}

    @router.delete("/requests")
    async def clear_requests() -> dict[str, Any]:
        deleted = await db.clear_request_logs()
        return {"deleted": deleted}

    @router.get("/metrics")
    async def metrics_summary(
        hours: int = Query(default=24, ge=0, le=8760),
        model: str | None = Query(default=None),
        instance_id: str | None = Query(default=None),
        protocol: str | None = Query(default=None),
        group_by: Literal["server", "model", "protocol", "recipe"] = Query(default="server"),
    ) -> dict[str, Any]:
        return await db.get_metrics_summary(
            hours=hours,
            model=model or None,
            instance_id=instance_id or None,
            protocol=protocol or None,
            group_by=group_by,
        )

    # ---- Runtime Settings ----

    @router.get("/settings")
    async def get_runtime_settings() -> dict[str, Any]:
        route_unknown = await db.get_setting("route_unknown_models_to_default", True)
        return {
            "route_unknown_models_to_default": bool(route_unknown),
            "default_idle_timeout_minutes": settings.default_idle_timeout_minutes,
            "default_idle_action": settings.default_idle_action,
            "default_max_spend_usd": settings.default_max_spend_usd,
            "default_connection_mode": settings.default_connection_mode,
            "notifications_enabled": settings.notifications_enabled,
        }

    @router.patch("/settings")
    async def update_runtime_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
        if req.route_unknown_models_to_default is not None:
            await db.set_setting(
                "route_unknown_models_to_default", bool(req.route_unknown_models_to_default)
            )
        return await get_runtime_settings()

    return router
