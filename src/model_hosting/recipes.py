"""Declarative YAML model recipes and container startup script generation."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class HardwareRequirements(BaseModel):
    num_gpus: int = Field(default=1, ge=1)
    min_vram_gb: int = Field(default=48, ge=8, description="Minimum VRAM per GPU in GB")
    min_compute_capability: float = Field(
        default=8.9,
        ge=6.0,
        description="Minimum CUDA compute capability (8.0=Ampere, 8.9=Ada, 9.0=Hopper, 10.0/12.0=Blackwell)",
    )
    min_host_ram_gb: int = Field(default=32, ge=8, description="Minimum system RAM in GB")
    min_disk_gb: int = Field(default=100, ge=20, description="Disk space to allocate in GB")
    min_inet_down_mbps: int = Field(
        default=300, ge=0, description="Minimum host download speed in Mbps"
    )
    min_reliability: float = Field(default=0.98, ge=0.0, le=1.0)
    verified_only: bool = True
    max_dph: float | None = Field(default=None, gt=0, description="Optional max $/hr")
    cpu_arch: str | None = Field(
        default="amd64",
        description="Required host CPU architecture ('amd64' for standard x86_64 Docker images, 'arm64' for Grace/GB10, or null for any)",
    )
    preferred_gpus: list[str] = Field(default_factory=list)
    allowed_gpus: list[str] = Field(default_factory=list)
    excluded_gpus: list[str] = Field(default_factory=lambda: ["GB10"])


class Recipe(BaseModel):
    id: str
    name: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    model_id: str
    served_model_name: str | None = None
    engine: Literal["vllm", "sglang", "custom"] = "vllm"
    image: str
    port: int = Field(default=8000, ge=1024, le=65535)
    anthropic_native: bool = True
    context_length: int = Field(default=262144, ge=4096)
    max_output_tokens: int = Field(default=32768, ge=1024)
    vision: bool = False
    env: dict[str, str] = Field(default_factory=dict)
    args: list[str] = Field(default_factory=list)
    start_command: str | None = None
    hardware: HardwareRequirements = Field(default_factory=HardwareRequirements)
    notes: str = ""

    @property
    def effective_served_model_name(self) -> str:
        return self.served_model_name or self.id


class RecipeRegistry:
    """Loads and caches YAML model recipes from a directory."""

    def __init__(self, recipes_dir: Path) -> None:
        self.recipes_dir = recipes_dir

    def list_recipes(self) -> list[Recipe]:
        if not self.recipes_dir.exists():
            return []
        recipes: list[Recipe] = []
        for path in sorted(self.recipes_dir.glob("*.y*ml")):
            if path.name.startswith("_"):
                continue
            try:
                raw = yaml.safe_load(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    continue
                if "id" not in raw:
                    raw["id"] = path.stem
                recipes.append(Recipe.model_validate(raw))
            except Exception as exc:
                raise ValueError(f"Failed to parse recipe {path}: {exc}") from exc
        recipes.sort(key=lambda r: (0 if "recommended" in r.tags else 1, -r.context_length, r.id))
        return recipes

    def get(self, recipe_id: str) -> Recipe | None:
        for recipe in self.list_recipes():
            if recipe.id == recipe_id:
                return recipe
        return None

    def save_recipe(self, recipe: Recipe) -> Path:
        slug = "".join(c if (c.isalnum() or c in "-_") else "-" for c in recipe.id.strip().lower())
        slug = slug.strip("-_")
        if not slug:
            raise ValueError("Recipe id must contain alphanumeric characters")
        cleaned = recipe.model_copy(update={"id": slug})
        self.recipes_dir.mkdir(parents=True, exist_ok=True)
        path = self.recipes_dir / f"{slug}.yaml"
        payload = cleaned.model_dump(exclude_none=True)
        path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return path

    def delete_recipe(self, recipe_id: str) -> bool:
        for ext in ("yaml", "yml"):
            path = self.recipes_dir / f"{recipe_id}.{ext}"
            if path.is_file():
                path.unlink()
                return True
        return False


def build_serve_command(recipe: Recipe, api_key: str) -> str:
    """Construct the exact inference engine command for a recipe."""
    if recipe.start_command:
        return recipe.start_command.format(
            model_id=recipe.model_id,
            served_model_name=recipe.effective_served_model_name,
            port=recipe.port,
            api_key=api_key,
        )

    if recipe.engine == "vllm":
        cmd = [
            "vllm",
            "serve",
            recipe.model_id,
            "--host",
            "0.0.0.0",
            "--port",
            str(recipe.port),
            "--served-model-name",
            recipe.effective_served_model_name,
        ]
        if api_key:
            cmd.extend(["--api-key", api_key])
        if recipe.hardware.num_gpus > 1 and "--tensor-parallel-size" not in recipe.args:
            cmd.extend(["--tensor-parallel-size", str(recipe.hardware.num_gpus)])
        cmd.extend(recipe.args)
        return " ".join(shlex.quote(part) for part in cmd)

    if recipe.engine == "sglang":
        cmd = [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            recipe.model_id,
            "--host",
            "0.0.0.0",
            "--port",
            str(recipe.port),
            "--served-model-name",
            recipe.effective_served_model_name,
        ]
        if api_key:
            cmd.extend(["--api-key", api_key])
        if recipe.hardware.num_gpus > 1 and "--tp" not in recipe.args:
            cmd.extend(["--tp", str(recipe.hardware.num_gpus)])
        if "--enable-metrics" not in recipe.args:
            cmd.append("--enable-metrics")
        cmd.extend(recipe.args)
        return " ".join(shlex.quote(part) for part in cmd)

    raise ValueError(f"Recipe {recipe.id} has engine='custom' without start_command")


def build_onstart_script(
    recipe: Recipe,
    api_key: str,
    hf_token: str = "",
) -> str:
    """Build an idempotent bash onstart script for Vast.ai containers.

    Writes a standalone /tmp/mh-start.sh script via quoted heredoc to avoid nested
    quoting pitfalls and mirrors all download + engine output to both
    /var/log/model-server.log and container stdout (/proc/1/fd/1).
    """
    inner_lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        "export HF_HOME=/workspace/hf-cache",
        "export HF_XET_HIGH_PERFORMANCE=1",
        "export PYTHONUNBUFFERED=1",
        'python3 -c "import hf_transfer" 2>/dev/null && export HF_HUB_ENABLE_HF_TRANSFER=1 || true',
    ]

    if hf_token:
        inner_lines.append(f"export HF_TOKEN={shlex.quote(hf_token)}")
        inner_lines.append(f"export HUGGING_FACE_HUB_TOKEN={shlex.quote(hf_token)}")

    for k, v in recipe.env.items():
        inner_lines.append(f"export {k}={shlex.quote(str(v))}")

    serve_cmd = build_serve_command(recipe, api_key=api_key)
    py_download = (
        f"from huggingface_hub import snapshot_download; "
        f'p = snapshot_download("{recipe.model_id}"); '
        f'print("[model-hosting] Downloaded to:", p, flush=True)'
    )

    inner_lines.extend(
        [
            f'echo "[model-hosting] Starting recipe={recipe.id} model={recipe.model_id} engine={recipe.engine}"',
            f'echo "[model-hosting] Pre-downloading {recipe.model_id} to $HF_HOME..."',
            f"python3 -u -c {shlex.quote(py_download)}",
            "DL_RC=$?",
            'if [ "$DL_RC" -ne 0 ]; then',
            '  echo "[model-hosting] Pre-download exited with code $DL_RC; proceeding to engine launch..."',
            "fi",
            f'echo "[model-hosting] Launching {recipe.engine}..."',
            f"exec {serve_cmd}",
        ]
    )

    inner_script = "\n".join(inner_lines)

    outer_lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        "mkdir -p /workspace/hf-cache /var/log /var/run",
        'if [ -f /var/run/model-server.pid ]; then kill "$(cat /var/run/model-server.pid)" 2>/dev/null || true; fi',
        "cat <<'MH_SCRIPT_EOF' > /tmp/mh-start.sh",
        inner_script,
        "MH_SCRIPT_EOF",
        "chmod +x /tmp/mh-start.sh",
        "if [ -w /proc/1/fd/1 ]; then",
        "  nohup bash -c '/tmp/mh-start.sh 2>&1 | tee -a /var/log/model-server.log /proc/1/fd/1 >/dev/null' </dev/null >/dev/null 2>&1 &",
        "else",
        "  nohup /tmp/mh-start.sh >> /var/log/model-server.log 2>&1 </dev/null &",
        "fi",
        "echo $! > /var/run/model-server.pid",
    ]
    return "\n".join(outer_lines) + "\n"
