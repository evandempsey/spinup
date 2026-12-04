"""Abstract base classes and typed models for cloud GPU providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from model_hosting.recipes import HardwareRequirements


class ProviderError(RuntimeError):
    """Raised when a cloud provider API call fails."""

    def __init__(self, message: str, status_code: int | None = None, detail: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


class GPUOffer(BaseModel):
    provider: str
    offer_id: str
    host_id: str = ""
    gpu_name: str
    num_gpus: int
    vram_per_gpu_gb: float
    total_vram_gb: float
    compute_capability: float
    host_ram_gb: float
    disk_space_gb: float
    inet_down_mbps: float
    inet_up_mbps: float
    dph_total: float
    storage_cost_per_gb_month: float = 0.0
    reliability: float
    verified: bool
    geolocation: str = ""
    direct_port_count: int = 0
    cuda_max_good: float = 0.0
    cpu_arch: str = "amd64"
    score: float = 0.0


class CreateInstanceParams(BaseModel):
    offer_id: str
    image: str
    disk_gb: float
    label: str
    onstart: str
    env: dict[str, str] = Field(default_factory=dict)
    expose_port: int = 8000
    num_gpus: int = 1


class RemoteInstance(BaseModel):
    provider: str
    provider_instance_id: str
    host_id: str = ""
    label: str = ""
    actual_status: str = ""
    intended_status: str = ""
    status_msg: str = ""
    gpu_name: str = ""
    num_gpus: int = 1
    dph_total: float = 0.0
    disk_gb: float = 0.0
    ssh_host: str | None = None
    ssh_port: int | None = None
    public_ipaddr: str | None = None
    direct_port: int | None = None
    direct_url: str | None = None
    gpu_util: float | None = None
    gpu_temp: float | None = None
    vmem_usage_gb: float | None = None
    vmem_total_gb: float | None = None
    cpu_util: float | None = None
    ram_usage_gb: float | None = None
    ram_total_gb: float | None = None


class CloudProvider(ABC):
    name: str

    @abstractmethod
    async def search_offers(
        self,
        requirements: HardwareRequirements,
        limit: int = 15,
        blocked_host_ids: set[str] | None = None,
    ) -> list[GPUOffer]:
        """Search marketplace offers matching hardware requirements."""

    @abstractmethod
    async def create_instance(self, params: CreateInstanceParams) -> str:
        """Provision a remote instance from an offer and return its provider instance ID."""

    @abstractmethod
    async def list_instances(self) -> list[RemoteInstance]:
        """List all instances currently owned on this provider."""

    @abstractmethod
    async def get_instance(self, provider_instance_id: str) -> RemoteInstance | None:
        """Fetch a single instance's current state."""

    @abstractmethod
    async def stop_instance(self, provider_instance_id: str) -> None:
        """Stop an instance (pauses GPU billing; storage may continue billing)."""

    @abstractmethod
    async def start_instance(self, provider_instance_id: str) -> None:
        """Resume a stopped instance."""

    @abstractmethod
    async def destroy_instance(self, provider_instance_id: str) -> None:
        """Permanently destroy an instance ($0/hr)."""

    @abstractmethod
    async def fetch_logs(self, provider_instance_id: str, tail: int = 200) -> str:
        """Fetch recent container/daemon logs."""

    @abstractmethod
    async def check_account(self) -> dict[str, Any]:
        """Verify API key and return basic account/SSH key diagnostics."""
