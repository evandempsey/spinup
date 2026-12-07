"""Vast.ai REST API v0 async provider implementation."""

from __future__ import annotations

import asyncio
import re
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

VAST_BASE_URL = "https://console.vast.ai/api/v0"

_SSH_NOISE_PATTERNS = (
    re.compile(r"^Connection from ::1 port \d+ on ::1 port 22"),
    re.compile(r'^chroot\("/run/sshd"\): Operation not permitted'),
    re.compile(r"^Warning: Permanently added 'ssh\d*\.vast\.ai'"),
    re.compile(r"^Error: remote port forwarding failed for listen port \d+"),
    re.compile(r"^ssh: connect to host ssh\d*\.vast\.ai port \d+:"),
)
_TIMESTAMP_ONLY_RE = re.compile(
    r"^(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d+\s+\d{2}:\d{2}:\d{2}(\s+[AP]M)?\s+UTC\s+\d{4}$"
)


def strip_vast_ssh_noise(text: str) -> str:
    """Remove repetitive Vast sshd / reverse-port-forwarding spam while keeping real logs."""
    raw_lines = text.splitlines()
    kept: list[str] = []
    skipped = 0
    for idx, line in enumerate(raw_lines):
        stripped = line.strip()
        if any(p.search(stripped) for p in _SSH_NOISE_PATTERNS):
            skipped += 1
            continue
        # Drop bare UTC timestamp lines emitted right before ssh reverse-forward spam
        if _TIMESTAMP_ONLY_RE.match(stripped) and idx + 1 < len(raw_lines):
            nxt = raw_lines[idx + 1].strip()
            if any(p.search(nxt) for p in _SSH_NOISE_PATTERNS):
                skipped += 1
                continue
        kept.append(line)
    if skipped > 0:
        kept.insert(0, f"[filtered {skipped} repetitive Vast SSH daemon lines]")
    return "\n".join(kept)


def _to_gb(val: Any) -> float:
    """Vast returns gpu_ram/cpu_ram in MB on REST bundles; normalize safely to GB."""
    try:
        num = float(val or 0)
    except (TypeError, ValueError):
        return 0.0
    if num > 512:
        return round(num / 1024.0, 1)
    return round(num, 1)


def _to_compute_cap(val: Any) -> float:
    try:
        num = float(val or 0)
    except (TypeError, ValueError):
        return 0.0
    if num > 50:
        return round(num / 100.0, 1)
    return round(num, 1)


class VastProvider(CloudProvider):
    name = "vast"

    def __init__(
        self,
        api_key: str,
        base_url: str = VAST_BASE_URL,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self._external_client = client

    def _ensure_api_key(self) -> None:
        if not self.api_key:
            raise ProviderError(
                "VAST_API_KEY is not configured. Add it to .env or set it in Settings."
            )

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
                f"Vast API {method} {path} failed ({resp.status_code}): {text}",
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
        query: dict[str, Any] = {
            "rentable": {"eq": True},
            "rented": {"eq": False},
            "num_gpus": {"eq": requirements.num_gpus},
            "gpu_ram": {"gte": requirements.min_vram_gb * 1000},
            "cpu_ram": {"gte": requirements.min_host_ram_gb * 1000},
            "disk_space": {"gte": requirements.min_disk_gb},
            "inet_down": {"gte": requirements.min_inet_down_mbps},
            "reliability2": {"gte": requirements.min_reliability},
            "compute_cap": {"gte": int(round(requirements.min_compute_capability * 100))},
            "type": "on-demand",
            "order": [["dph_total", "asc"]],
            "limit": max(limit * 3, 40),
        }
        if requirements.verified_only:
            query["verified"] = {"eq": True}
        if requirements.max_dph is not None:
            query["dph_total"] = {"lte": requirements.max_dph}
        if requirements.cpu_arch:
            query["cpu_arch"] = {"eq": requirements.cpu_arch}

        data = await self._request("POST", "/bundles/", json_body=query)
        raw_offers = data.get("offers", []) if isinstance(data, dict) else []

        preferred_lower = [g.lower() for g in requirements.preferred_gpus]
        allowed_lower = [g.lower() for g in requirements.allowed_gpus]
        excluded_lower = [g.lower() for g in requirements.excluded_gpus]

        parsed: list[GPUOffer] = []
        blocked = blocked_host_ids or set()
        for item in raw_offers:
            host_id = str(item.get("machine_id") or item.get("host_id") or "")
            if host_id and host_id in blocked:
                continue
            gpu_name = str(item.get("gpu_name") or "Unknown GPU")
            gpu_lower = gpu_name.lower()
            if excluded_lower and any(ex in gpu_lower for ex in excluded_lower):
                continue
            if allowed_lower and not any(a in gpu_lower for a in allowed_lower):
                continue
            item_arch = str(item.get("cpu_arch") or "amd64").lower()
            if requirements.cpu_arch and item_arch != requirements.cpu_arch.lower():
                continue

            num_gpus = int(item.get("num_gpus") or 1)
            vram_per_gpu = _to_gb(item.get("gpu_ram"))
            total_vram = round(vram_per_gpu * num_gpus, 1)
            host_ram = _to_gb(item.get("cpu_ram"))
            dph = float(item.get("dph_total") or 0.0)
            inet_down = float(item.get("inet_down") or 0.0)
            reliability = float(item.get("reliability2") or item.get("reliability") or 0.0)
            is_preferred = any(p in gpu_lower for p in preferred_lower)

            # Composite ranking score (lower is better): $/hr adjusted slightly for speed & preference
            speed_bonus = min(inet_down / 2000.0, 0.15)
            pref_bonus = 0.08 if is_preferred else 0.0
            score = round(max(dph - speed_bonus - pref_bonus, 0.01), 4)

            parsed.append(
                GPUOffer(
                    provider=self.name,
                    offer_id=str(item.get("id")),
                    host_id=host_id,
                    gpu_name=gpu_name,
                    num_gpus=num_gpus,
                    vram_per_gpu_gb=vram_per_gpu,
                    total_vram_gb=total_vram,
                    compute_capability=_to_compute_cap(item.get("compute_cap")),
                    host_ram_gb=host_ram,
                    disk_space_gb=round(float(item.get("disk_space") or 0.0), 1),
                    inet_down_mbps=round(inet_down, 1),
                    inet_up_mbps=round(float(item.get("inet_up") or 0.0), 1),
                    dph_total=round(dph, 4),
                    storage_cost_per_gb_month=round(float(item.get("storage_cost") or 0.0), 4),
                    reliability=round(reliability, 4),
                    verified=bool(item.get("verified"))
                    or str(item.get("verification") or "").lower() == "verified",
                    geolocation=str(item.get("geolocation") or ""),
                    direct_port_count=int(item.get("direct_port_count") or 0),
                    cuda_max_good=float(item.get("cuda_max_good") or 0.0),
                    cpu_arch=item_arch,
                    score=score,
                )
            )

        parsed.sort(key=lambda o: (o.dph_total, -o.inet_down_mbps))
        return parsed[:limit]

    async def create_instance(self, params: CreateInstanceParams) -> str:
        env_map: dict[str, str] = {f"-p {params.expose_port}:{params.expose_port}": "1"}
        env_map.update({k: str(v) for k, v in params.env.items()})

        payload: dict[str, Any] = {
            "client_id": "me",
            "image": params.image,
            "disk": float(params.disk_gb),
            "label": params.label,
            "runtype": "ssh",
            "target_state": "running",
            "env": env_map,
            "onstart": params.onstart,
        }
        data = await self._request("PUT", f"/asks/{params.offer_id}/", json_body=payload)
        if not isinstance(data, dict) or not data.get("success", True):
            raise ProviderError(
                f"Vast failed to create instance from offer {params.offer_id}: {data}"
            )
        new_id = data.get("new_contract")
        if not new_id:
            raise ProviderError(f"Vast response missing new_contract ID: {data}")
        return str(new_id)

    def _parse_instance(self, item: dict[str, Any], target_port: int = 8000) -> RemoteInstance:
        ports = item.get("ports") or {}
        direct_port: int | None = None
        port_key = f"{target_port}/tcp"
        if isinstance(ports, dict) and port_key in ports:
            mappings = ports[port_key]
            if isinstance(mappings, list) and mappings:
                host_port = mappings[0].get("HostPort")
                if host_port:
                    direct_port = int(host_port)

        ssh_port_raw = item.get("ssh_port")
        public_ip = item.get("public_ipaddr")
        direct_url = f"http://{public_ip}:{direct_port}" if (public_ip and direct_port) else None

        def _opt_float(key: str) -> float | None:
            val = item.get(key)
            if val is None:
                return None
            try:
                f = float(val)
                return None if f < 0 else round(f, 2)
            except (TypeError, ValueError):
                return None

        vmem_total = _to_gb(item.get("gpu_total_ram") or item.get("gpu_ram"))
        ram_total = _to_gb(item.get("mem_limit") or item.get("cpu_ram"))
        return RemoteInstance(
            provider=self.name,
            provider_instance_id=str(item.get("id")),
            host_id=str(item.get("machine_id") or item.get("host_id") or ""),
            label=str(item.get("label") or ""),
            actual_status=str(item.get("actual_status") or item.get("cur_state") or "unknown"),
            intended_status=str(item.get("intended_status") or item.get("next_state") or ""),
            status_msg=str(item.get("status_msg") or ""),
            gpu_name=str(item.get("gpu_name") or ""),
            num_gpus=int(item.get("num_gpus") or 1),
            dph_total=float(item.get("dph_total") or 0.0),
            disk_gb=float(item.get("disk_space") or 0.0),
            ssh_host=item.get("ssh_host"),
            ssh_port=int(ssh_port_raw) if ssh_port_raw else None,
            public_ipaddr=public_ip,
            direct_port=direct_port,
            direct_url=direct_url,
            gpu_util=_opt_float("gpu_util"),
            gpu_temp=_opt_float("gpu_temp"),
            vmem_usage_gb=_opt_float("vmem_usage"),
            vmem_total_gb=vmem_total if vmem_total > 0 else None,
            cpu_util=_opt_float("cpu_util"),
            ram_usage_gb=_opt_float("mem_usage"),
            ram_total_gb=ram_total if ram_total > 0 else None,
        )

    async def list_instances(self) -> list[RemoteInstance]:
        data = await self._request("GET", "/instances/", params={"owner": "me"})
        raw = data.get("instances", []) if isinstance(data, dict) else []
        return [self._parse_instance(item) for item in raw]

    async def get_instance(self, provider_instance_id: str) -> RemoteInstance | None:
        instances = await self.list_instances()
        for inst in instances:
            if inst.provider_instance_id == str(provider_instance_id):
                return inst
        return None

    async def stop_instance(self, provider_instance_id: str) -> None:
        await self._request(
            "PUT",
            f"/instances/{provider_instance_id}/",
            json_body={"state": "stopped"},
        )

    async def start_instance(self, provider_instance_id: str) -> None:
        await self._request(
            "PUT",
            f"/instances/{provider_instance_id}/",
            json_body={"state": "running"},
        )

    async def destroy_instance(self, provider_instance_id: str) -> None:
        await self._request("DELETE", f"/instances/{provider_instance_id}/")

    async def _poll_logs(self, provider_instance_id: str, *, tail: int, daemon_logs: bool) -> str:
        data = await self._request(
            "PUT",
            f"/instances/request_logs/{provider_instance_id}/",
            json_body={"tail": str(tail), "daemon_logs": "true" if daemon_logs else "false"},
        )
        result_url = data.get("result_url") if isinstance(data, dict) else None
        if not result_url:
            return str(data.get("msg") or "No logs available yet.")

        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            for attempt in range(4):
                resp = await client.get(result_url)
                if resp.status_code == 200:
                    return resp.text
                if attempt < 3:
                    await asyncio.sleep(1.0)
        return "Logs requested from Vast; still uploading. Try refreshing in a moment."

    async def fetch_logs(self, provider_instance_id: str, tail: int = 200) -> str:
        text = await self._poll_logs(provider_instance_id, tail=tail, daemon_logs=False)
        if "No such container" in text:
            daemon = await self._poll_logs(provider_instance_id, tail=tail, daemon_logs=True)
            return (
                "[Container not created yet — Vast host is still pulling the Docker image]\n\n"
                + daemon
            )
        return text

    async def list_ssh_keys(self) -> list[dict[str, Any]]:
        data = await self._request("GET", "/ssh/")
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return data.get("ssh_keys", []) or data.get("keys", []) or []
        return []

    async def add_ssh_key(self, ssh_key: str) -> dict[str, Any]:
        cleaned = ssh_key.strip()
        if not cleaned or not cleaned.startswith(("ssh-", "ecdsa-", "sk-")):
            raise ProviderError(
                "Invalid SSH public key format (expected line starting with ssh-ed25519, ssh-rsa, etc.)."
            )
        existing = await self.list_ssh_keys()
        key_body = " ".join(cleaned.split()[:2])
        for item in existing:
            pub = str(item.get("public_key") or item.get("ssh_key") or "")
            if key_body and key_body in pub:
                return {"already_present": True, "ssh_keys_count": len(existing)}

        res = await self._request("POST", "/ssh/", json_body={"ssh_key": cleaned})
        updated = await self.list_ssh_keys()
        return {"already_present": False, "response": res, "ssh_keys_count": len(updated)}

    async def check_account(self) -> dict[str, Any]:
        user = await self._request("GET", "/users/current/")
        ssh_keys: list[dict[str, Any]] = []
        try:
            ssh_keys = await self.list_ssh_keys()
        except ProviderError:
            pass
        return {
            "provider": self.name,
            "connected": True,
            "email": user.get("email") if isinstance(user, dict) else None,
            "credit": user.get("credit") if isinstance(user, dict) else None,
            "balance": user.get("balance") if isinstance(user, dict) else None,
            "ssh_keys_count": len(ssh_keys),
        }
