"""Application configuration loaded from environment and .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _project_root() -> Path:
    # Always resolve the repo root cleanly even when `mh` is invoked from another directory
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "recipes").is_dir():
        return candidate
    cwd = Path.cwd()
    if (cwd / "recipes").is_dir():
        return cwd
    return candidate


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(_project_root() / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    vast_api_key: str = Field(default="", alias="VAST_API_KEY")
    runpod_api_key: str = Field(default="", alias="RUNPOD_API_KEY")
    hf_token: str = Field(default="", alias="HF_TOKEN")

    host: str = Field(default="127.0.0.1", alias="MH_HOST")
    port: int = Field(default=41880, alias="MH_PORT")

    ssh_key_path: str = Field(default="", alias="MH_SSH_KEY_PATH")
    default_idle_timeout_minutes: int = Field(
        default=30, ge=0, alias="MH_DEFAULT_IDLE_TIMEOUT_MINUTES"
    )
    default_idle_action: Literal["destroy", "stop"] = Field(
        default="destroy", alias="MH_DEFAULT_IDLE_ACTION"
    )
    default_max_spend_usd: float | None = Field(default=None, alias="MH_DEFAULT_MAX_SPEND_USD")
    notifications_enabled: bool = Field(default=True, alias="MH_NOTIFICATIONS_ENABLED")
    default_connection_mode: Literal["ssh_tunnel", "direct"] = Field(
        default="ssh_tunnel", alias="MH_DEFAULT_CONNECTION_MODE"
    )
    proxy_api_key: str = Field(default="", alias="MH_PROXY_API_KEY")

    data_dir: Path = Field(default_factory=lambda: _project_root() / ".data", alias="MH_DATA_DIR")
    recipes_dir: Path = Field(
        default_factory=lambda: _project_root() / "recipes", alias="MH_RECIPES_DIR"
    )

    # Background loop intervals (seconds)
    sync_interval_seconds: int = Field(default=10, alias="MH_SYNC_INTERVAL_SECONDS")
    health_interval_seconds: int = Field(default=5, alias="MH_HEALTH_INTERVAL_SECONDS")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "model_hosting.db"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.recipes_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
