"""Runpod REST API v2 async provider implementation (https://api.runpod.io/v2)."""

from __future__ import annotations

import base64
from typing import Any

import httpx

from model_hosting.providers.base import (
    CloudProvider,
    CreateInstanceParams,
    GPUOffer,
    ProviderError,
    RemoteInstance,
)
from model_hosting.recipes import HardwareRequirements

RUNPOD_BASE_URL = "https://api.runpod.io/v2"

# Approximate compute capabilities for common Runpod GPU models
_GPU_CC_HINTS: tuple[tuple[str, float], ...] = (
    ("b200", 10.0),
    ("b300", 10.0),
    ("rtx pro 6000", 12.0),
    ("rtx 5090", 12.0),
    ("h200", 9.0),
    ("h100", 9.0),
    ("l40s", 8.9),
    ("l40", 8.9),
    ("rtx 6000 ada", 8.9),
    ("rtx 4090", 8.9),
    ("a100", 8.0),
    ("a40", 8.6),
    ("a6000", 8.6),
)


def _infer_compute_cap(gpu_name: str) -> float:
    low = gpu_name.lower()
    for needle, cc in _GPU_CC_HINTS:
        if needle in low:
            return cc
    return 8.9


class RunpodProvider(CloudProvider):
    name = "runpod"

    def __init__(
        self,
        api_key: str,
        base_url: str = RUNPOD_BASE_URL,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self._external_client = client

    def _ensure_api_key(self) -> None:
        if not self.api_key:
            raise ProviderError("RUNPOD_API_KEY is not configured. Add it to .env to use Runpod.")

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> Any:
        self._ensure_api_key()
        url = f"{self.base_url}{path}"
        if self._external_client is not None:
            resp = await self._external_client.request(
                method,
                url,
                headers=self._headers(),
                params=params,
                json=json_body,
                timeout=timeout,
            )
        else:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                resp = await client.request(
                    method,
                    url,
                    headers=self._headers(),
                    params=params,
                    json=json_body,
                )

        if resp.status_code >= 400:
            text = resp.text[:500]
            raise ProviderError(
                f"Runpod API {method} {path} failed ({resp.status_code}): {text}",
                status_code=resp.status_code,
                detail=text,
            )
        if not resp.text.strip():
            return {}
        try:
            return resp.json()
        except ValueError:
            return {"raw": resp.text}

    async def search_offers(
        self,
        requirements: HardwareRequirements,
        limit: int = 15,
        blocked_host_ids: set[str] | None = None,
    ) -> list[GPUOffer]:
        data = await self._request("GET", "/catalog/gpu-types")
        raw_types = (
            data
            if isinstance(data, list)
            else data.get("data", data.get("gpuTypes", data.get("items", [])))
        )

        allowed_lower = [g.lower() for g in requirements.allowed_gpus]
        excluded_lower = [g.lower() for g in requirements.excluded_gpus]
        blocked = blocked_host_ids or set()

        offers: list[GPUOffer] = []
        for item in raw_types or []:
            if not isinstance(item, dict):
                continue
            gpu_id = str(item.get("id") or item.get("gpuTypeId") or item.get("displayName") or "")
            gpu_name = str(item.get("displayName") or gpu_id)
            if not gpu_id or gpu_id in blocked:
                continue

            low = f"{gpu_id} {gpu_name}".lower()
            if excluded_lower and any(ex in low for ex in excluded_lower):
                continue
            if allowed_lower and not any(a in low for a in allowed_lower):
                continue

            vram = float(item.get("memoryInGb") or item.get("vramGb") or 0.0)
            if vram < requirements.min_vram_gb:
                continue

            cc = _infer_compute_cap(gpu_name)
            if cc < requirements.min_compute_capability:
                continue

            price_per_gpu = float(
                item.get("securePrice")
                or item.get("communityPrice")
                or item.get("pricePerHr")
                or item.get("lowestPrice", {}).get("uninterruptablePrice")
                or 0.0
            )
            if price_per_gpu <= 0:
                continue
            dph_total = round(price_per_gpu * requirements.num_gpus, 4)
            if requirements.max_dph is not None and dph_total > requirements.max_dph:
                continue

            offers.append(
                GPUOffer(
                    provider=self.name,
                    offer_id=gpu_id,
                    host_id=gpu_id,
                    gpu_name=gpu_name,
                    num_gpus=requirements.num_gpus,
                    vram_per_gpu_gb=vram,
                    total_vram_gb=round(vram * requirements.num_gpus, 1),
                    compute_capability=cc,
                    host_ram_gb=float(
                        item.get("maxRamGb") or max(requirements.min_host_ram_gb, 64)
                    ),
                    disk_space_gb=float(requirements.min_disk_gb),
                    inet_down_mbps=2000.0,
                    inet_up_mbps=1000.0,
                    dph_total=dph_total,
                    storage_cost_per_gb_month=0.1,
                    reliability=0.999,
                    verified=True,
                    geolocation="Runpod Secure Cloud",
                    direct_port_count=1,
                    cpu_arch="amd64",
                    score=dph_total,
                )
            )

        offers.sort(key=lambda o: o.dph_total)
        return offers[:limit]

    async def create_instance(self, params: CreateInstanceParams) -> str:
        # Encode the onstart script cleanly in base64 so dockerArgs never suffers quoting issues
        b64_script = base64.b64encode(params.onstart.encode("utf-8")).decode("ascii")
        boot_cmd = (
            f"bash -lc 'echo {b64_script} | base64 -d > /tmp/mh-onstart.sh && "
            f"chmod +x /tmp/mh-onstart.sh && /tmp/mh-onstart.sh && tail -f /var/log/model-server.log'"
        )
        payload: dict[str, Any] = {
            "name": params.label,
            "imageName": params.image,
            "gpuTypeId": params.offer_id,
            "cloudType": "SECURE",
            "gpuCount": params.num_gpus,
            "volumeInGb": int(params.disk_gb),
            "containerDiskInGb": 40,
            "volumeMountPath": "/workspace",
            "ports": [f"{params.expose_port}/http", "22/tcp"],
            "env": {k: str(v) for k, v in params.env.items()},
            "dockerStartCmd": ["bash", "-lc", boot_cmd],
        }
        data = await self._request("POST", "/pods", json_body=payload)
        pod_id = data.get("id") if isinstance(data, dict) else None
        if not pod_id:
            raise ProviderError(f"Runpod response missing pod id: {data}")
        return str(pod_id)

    def _parse_pod(self, item: dict[str, Any], target_port: int = 8000) -> RemoteInstance:
        pod_id = str(item.get("id") or "")
        status_raw = str(item.get("desiredStatus") or item.get("status") or "unknown").lower()
        status_map = {
            "running": "running",
            "exited": "exited",
            "stopped": "stopped",
            "created": "loading",
            "starting": "loading",
        }
        actual = status_map.get(status_raw, status_raw)
        gpu = item.get("gpu") or {}
        gpu_name = str(
            item.get("gpuTypeId")
            or (gpu.get("displayName") if isinstance(gpu, dict) else "")
            or item.get("machine", {}).get("gpuDisplayName")
            or ""
        )
        direct_url = f"https://{pod_id}-{target_port}.proxy.runpod.net" if pod_id else None
        return RemoteInstance(
            provider=self.name,
            provider_instance_id=pod_id,
            host_id=str(item.get("machineId") or item.get("dataCenterId") or ""),
            label=str(item.get("name") or ""),
            actual_status=actual,
            intended_status=status_raw,
            status_msg=str(item.get("lastStatusChange") or ""),
            gpu_name=gpu_name,
            num_gpus=int(item.get("gpuCount") or 1),
            dph_total=float(item.get("costPerHr") or 0.0),
            disk_gb=float(item.get("volumeInGb") or 0.0),
            direct_url=direct_url,
            vmem_total_gb=float(item.get("vramGb") or 0.0) or None,
        )

    async def list_instances(self) -> list[RemoteInstance]:
        data = await self._request("GET", "/pods")
        raw = data if isinstance(data, list) else data.get("data", data.get("pods", []))
        return [self._parse_pod(item) for item in (raw or []) if isinstance(item, dict)]

    async def get_instance(self, provider_instance_id: str) -> RemoteInstance | None:
        try:
            data = await self._request("GET", f"/pods/{provider_instance_id}")
            if isinstance(data, dict) and data.get("id"):
                return self._parse_pod(data)
        except ProviderError as exc:
            if exc.status_code == 404:
                return None
            raise
        return None

    async def stop_instance(self, provider_instance_id: str) -> None:
        await self._request(
            "POST",
            f"/pods/{provider_instance_id}/action",
            json_body={"action": "stop"},
        )

    async def start_instance(self, provider_instance_id: str) -> None:
        await self._request(
            "POST",
            f"/pods/{provider_instance_id}/action",
            json_body={"action": "start"},
        )

    async def destroy_instance(self, provider_instance_id: str) -> None:
        await self._request("DELETE", f"/pods/{provider_instance_id}")

    async def fetch_logs(self, provider_instance_id: str, tail: int = 200) -> str:
        try:
            data = await self._request(
                "GET", f"/pods/{provider_instance_id}/logs", params={"tail": tail}
            )
            if isinstance(data, dict):
                return str(data.get("logs") or data.get("raw") or "No logs returned yet.")
            return str(data)
        except ProviderError as exc:
            return f"Runpod log stream unavailable via REST ({exc.status_code}); check Runpod console or pod proxy."

    async def check_account(self) -> dict[str, Any]:
        pods = await self.list_instances()
        return {
            "provider": self.name,
            "connected": True,
            "pods_count": len(pods),
        }
