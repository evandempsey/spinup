"""Typer + Rich CLI (`mh`) for spinning up, monitoring, and stopping remote GPU models."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from model_hosting.agents import build_agent_launch, detect_installed_agents
from model_hosting.api.routes import find_local_ssh_public_key
from model_hosting.config import Settings, get_settings
from model_hosting.providers.runpod import RunpodProvider
from model_hosting.providers.vast import VastProvider
from model_hosting.recipes import RecipeRegistry

app = typer.Typer(
    name="mh",
    help="Spin up remote LLM models on Vast.ai with a local OpenAI & Anthropic proxy and dashboard.",
    no_args_is_help=True,
)
console = Console()


def _server_url(settings: Settings) -> str:
    return settings.base_url.rstrip("/")


def _api_request(
    settings: Settings,
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    url = f"{_server_url(settings)}{path}"
    try:
        resp = httpx.request(method, url, params=params, json=json_body, timeout=timeout)
    except httpx.ConnectError as exc:
        console.print(
            f"[red]Could not connect to local server at {_server_url(settings)}.[/red]\n"
            "Start it first in another terminal with: [bold cyan]uv run mh serve[/bold cyan]"
        )
        raise typer.Exit(code=1) from exc

    if resp.status_code >= 400:
        detail = resp.text
        try:
            detail = resp.json().get("detail", detail)
        except ValueError:
            pass
        console.print(f"[red]Error ({resp.status_code}):[/red] {detail}")
        raise typer.Exit(code=1)
    return resp.json()


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    s = int(max(0, seconds))
    mins, sec = divmod(s, 60)
    hrs, mins = divmod(mins, 60)
    if hrs:
        return f"{hrs}h {mins:02d}m"
    return f"{mins}m {sec:02d}s"


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Bind host (default from MH_HOST / 127.0.0.1)"),
    port: int | None = typer.Option(None, help="Bind port (default from MH_PORT / 41880)"),
    reload: bool = typer.Option(False, help="Enable auto-reload for backend development"),
) -> None:
    """Start the local proxy (OpenAI + Anthropic), lifecycle monitor, and web dashboard."""
    settings = get_settings()
    bind_host = host or settings.host
    bind_port = port or settings.port
    console.print(
        Panel.fit(
            f"[bold green]Model Hosting Control Plane[/bold green]\n"
            f"Dashboard:        [cyan]http://{bind_host}:{bind_port}[/cyan]\n"
            f"OpenAI Base URL:  [cyan]http://{bind_host}:{bind_port}/v1[/cyan]\n"
            f"Anthropic URL:    [cyan]http://{bind_host}:{bind_port}[/cyan]\n"
            f"Idle Auto-Action: [yellow]{settings.default_idle_timeout_minutes}m -> {settings.default_idle_action}[/yellow]",
            border_style="green",
        )
    )
    uvicorn.run(
        "model_hosting.server:app",
        host=bind_host,
        port=bind_port,
        reload=reload,
        log_level="info",
    )


@app.command()
def doctor() -> None:
    """Verify Vast API key, account SSH keys, local ssh binary, recipes, and server health."""
    settings = get_settings()
    table = Table(title="Model Hosting Diagnostics", show_header=True)
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    # 1. SSH binary
    ssh_bin = shutil.which("ssh")
    table.add_row(
        "ssh binary",
        "[green]OK[/green]" if ssh_bin else "[red]MISSING[/red]",
        ssh_bin or "Install OpenSSH",
    )

    # 2. Local SSH key
    ssh_dir = Path.home() / ".ssh"
    try:
        pub_keys = list(ssh_dir.glob("*.pub")) if ssh_dir.exists() else []
        table.add_row(
            "Local SSH keys",
            "[green]OK[/green]" if pub_keys else "[yellow]NONE FOUND[/yellow]",
            ", ".join(p.name for p in pub_keys[:3]) if pub_keys else "Run `ssh-keygen -t ed25519`",
        )
    except PermissionError:
        table.add_row(
            "Local SSH keys", "[dim]RESTRICTED[/dim]", "Cannot inspect ~/.ssh in this environment"
        )

    # 3. Recipes
    reg = RecipeRegistry(settings.recipes_dir)
    loaded = reg.list_recipes()
    table.add_row(
        "Recipes",
        "[green]OK[/green]" if loaded else "[yellow]EMPTY[/yellow]",
        f"{len(loaded)} loaded from {settings.recipes_dir}",
    )

    # 4. Vast API key & account
    if not settings.vast_api_key:
        table.add_row(
            "Vast.ai API", "[red]NOT SET[/red]", "Copy .env.example -> .env and set VAST_API_KEY"
        )
    else:

        async def _check_vast() -> dict[str, Any]:
            return await VastProvider(settings.vast_api_key).check_account()

        try:
            acct = asyncio.run(_check_vast())
            ssh_cnt = acct.get("ssh_keys_count", 0)
            credit = acct.get("credit") or acct.get("balance")
            table.add_row(
                "Vast.ai API",
                "[green]CONNECTED[/green]",
                f"{acct.get('email') or 'ok'} · balance=${credit} · Vast SSH keys={ssh_cnt}",
            )
            if ssh_cnt == 0:
                table.add_row(
                    "Vast SSH key",
                    "[yellow]ACTION NEEDED[/yellow]",
                    "Add your ~/.ssh/id_ed25519.pub at https://cloud.vast.ai/account/ for SSH tunneling",
                )
        except Exception as exc:
            table.add_row("Vast.ai API", "[red]ERROR[/red]", str(exc))

    # 5. Local server
    try:
        r = httpx.get(f"{_server_url(settings)}/api/health", timeout=2.0)
        if r.status_code == 200:
            h = r.json()
            table.add_row(
                "Local Daemon",
                "[green]RUNNING[/green]",
                f"{_server_url(settings)} ({h.get('ready_instances', 0)} ready)",
            )
        else:
            table.add_row("Local Daemon", "[yellow]UNHEALTHY[/yellow]", f"HTTP {r.status_code}")
    except Exception:
        table.add_row("Local Daemon", "[dim]STOPPED[/dim]", "Start with `uv run mh serve`")

    console.print(table)


@app.command("ssh-setup")
def ssh_setup(
    key_path: Path | None = typer.Option(
        None, "--key-path", "-i", help="Path to SSH public key (default: ~/.ssh/id_ed25519.pub)"
    ),
    generate: bool = typer.Option(
        False, "--generate", help="Generate ~/.ssh/id_ed25519 if no local SSH key exists"
    ),
) -> None:
    """Register your local SSH public key on Vast.ai using VAST_API_KEY."""
    settings = get_settings()
    if not settings.vast_api_key:
        console.print("[red]VAST_API_KEY is not set.[/red] Add it to .env first.")
        raise typer.Exit(code=1)

    pub_path: Path | None = None
    pub_text: str = ""

    if key_path is not None:
        candidate = key_path.expanduser()
        if candidate.suffix != ".pub" and Path(f"{candidate}.pub").is_file():
            candidate = Path(f"{candidate}.pub")
        if not candidate.is_file():
            console.print(f"[red]Public key file not found:[/red] {candidate}")
            raise typer.Exit(code=1)
        pub_path = candidate
        pub_text = candidate.read_text(encoding="utf-8").strip()
    else:
        found = find_local_ssh_public_key(settings.ssh_key_path)
        if found:
            pub_path, pub_text = found
        elif generate:
            target = Path.home() / ".ssh" / "id_ed25519"
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            subprocess.run(
                ["ssh-keygen", "-t", "ed25519", "-f", str(target), "-N", "", "-C", "model-hosting"],
                check=True,
            )
            pub_path = Path(f"{target}.pub")
            pub_text = pub_path.read_text(encoding="utf-8").strip()
            console.print(f"[green]Generated new SSH key:[/green] {pub_path}")
        else:
            console.print(
                "[yellow]No local SSH public key found in ~/.ssh/id_ed25519.pub or id_rsa.pub.[/yellow]\n"
                "Re-run with [bold cyan]uv run mh ssh-setup --generate[/bold cyan] to create and upload one automatically."
            )
            raise typer.Exit(code=1)

    async def _upload() -> dict[str, Any]:
        return await VastProvider(settings.vast_api_key).add_ssh_key(pub_text)

    try:
        res = asyncio.run(_upload())
    except Exception as exc:
        console.print(f"[red]Failed to register SSH key on Vast.ai:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if res.get("already_present"):
        console.print(
            f"[green]Already registered[/green] on Vast.ai: {pub_path} (total keys: {res['ssh_keys_count']})"
        )
    else:
        console.print(
            f"[green]Registered SSH key[/green] on Vast.ai from {pub_path} (total keys: {res['ssh_keys_count']})"
        )


def _fmt_context(tokens: int) -> str:
    if tokens >= 1048576 and tokens % 1048576 == 0:
        return f"{tokens // 1048576}M"
    if tokens % 1024 == 0:
        return f"{tokens // 1024}K"
    return f"{tokens:,}"


@app.command()
def recipes() -> None:
    """List available model recipes and their hardware requirements."""
    settings = get_settings()
    reg = RecipeRegistry(settings.recipes_dir)
    items = reg.list_recipes()

    table = Table(title="Model Recipes", show_header=True)
    table.add_column("ID", style="cyan bold", no_wrap=True)
    table.add_column("Model", style="white")
    table.add_column("Context", style="blue bold", justify="right")
    table.add_column("Engine")
    table.add_column("Min GPU")
    table.add_column("Host RAM")
    table.add_column("Disk")
    table.add_column("Tags")
    table.add_column("Anthropic")

    for r in items:
        hw = r.hardware
        lower_tags = {t.lower() for t in r.tags}
        badges: list[str] = []
        if "uncensored" in lower_tags or "abliterated" in lower_tags:
            badges.append("[yellow]uncensored[/yellow]")
        if "recommended" in lower_tags:
            badges.append("[green]recommended[/green]")
        table.add_row(
            r.id,
            r.model_id,
            _fmt_context(r.context_length),
            r.engine,
            f"{hw.num_gpus}× {hw.min_vram_gb}GB (CC≥{hw.min_compute_capability})",
            f"≥{hw.min_host_ram_gb}GB",
            f"{hw.min_disk_gb}GB",
            " ".join(badges) or "—",
            "[green]native[/green]" if r.anthropic_native else "[yellow]translated[/yellow]",
        )
    console.print(table)


@app.command()
def offers(
    recipe_id: str = typer.Argument(..., help="Recipe ID (e.g. qwen4-35b-a3b-fp8)"),
    provider: str = typer.Option("vast", "--provider", "-p", help="Cloud provider: vast or runpod"),
    limit: int = typer.Option(10, "--limit", "-n", help="Max offers to display"),
    max_dph: float | None = typer.Option(None, "--max-dph", help="Max $/hr cap"),
    unverified: bool = typer.Option(False, "--unverified", help="Include unverified Vast hosts"),
) -> None:
    """Search live Vast.ai or Runpod GPU offers matching a model recipe."""
    settings = get_settings()
    reg = RecipeRegistry(settings.recipes_dir)
    recipe = reg.get(recipe_id)
    if recipe is None:
        console.print(f"[red]Unknown recipe:[/red] {recipe_id}")
        raise typer.Exit(code=1)

    req = recipe.hardware.model_copy()
    if max_dph is not None:
        req.max_dph = max_dph
    if unverified:
        req.verified_only = False

    async def _search() -> list[Any]:
        if provider.lower() == "runpod":
            return await RunpodProvider(settings.runpod_api_key).search_offers(req, limit=limit)
        return await VastProvider(settings.vast_api_key).search_offers(req, limit=limit)

    try:
        results = asyncio.run(_search())
    except Exception as exc:
        console.print(f"[red]{provider} offer search failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"{provider.title()} Offers for {recipe.id} ({len(results)} shown)")
    table.add_column("Offer ID", style="cyan")
    table.add_column("GPU", style="bold")
    table.add_column("VRAM")
    table.add_column("Host RAM")
    table.add_column("Down Mbps")
    table.add_column("Rel")
    table.add_column("Location")
    table.add_column("$/hr", style="green bold", justify="right")

    for o in results:
        table.add_row(
            o.offer_id,
            f"{o.num_gpus}× {o.gpu_name}",
            f"{o.total_vram_gb:.0f} GB",
            f"{o.host_ram_gb:.0f} GB",
            f"{o.inet_down_mbps:.0f}",
            f"{o.reliability * 100:.1f}%",
            o.geolocation or "—",
            f"${o.dph_total:.3f}",
        )
    console.print(table)


@app.command()
def up(
    recipe_id: str = typer.Argument(..., help="Recipe ID (e.g. qwen4-35b-a3b-fp8)"),
    provider: str = typer.Option("vast", "--provider", "-p", help="Cloud provider: vast or runpod"),
    offer_id: str | None = typer.Option(
        None, "--offer-id", help="Specific offer/GPU ID (auto-picks cheapest if omitted)"
    ),
    idle: int | None = typer.Option(
        None, "--idle", help="Idle auto-shutdown timeout in minutes (0=disable)"
    ),
    idle_action: str | None = typer.Option(
        None, "--idle-action", help="'destroy' ($0/hr) or 'stop'"
    ),
    max_spend: float | None = typer.Option(
        None, "--max-spend", help="Hard spend cap in USD (auto-destroys if exceeded)"
    ),
    direct: bool = typer.Option(
        False, "--direct", help="Use direct public port instead of SSH tunnel"
    ),
    wait: bool = typer.Option(
        False, "--wait", "-w", help="Wait until the model endpoint is healthy"
    ),
) -> None:
    """Spin up a remote GPU model on Vast.ai or Runpod and register it with the local proxy."""
    settings = get_settings()
    payload: dict[str, Any] = {
        "recipe_id": recipe_id,
        "provider": provider.lower(),
        "offer_id": offer_id,
        "idle_timeout_minutes": idle,
        "idle_action": idle_action,
        "max_spend_usd": max_spend,
        "connection_mode": "direct" if (direct or provider.lower() == "runpod") else "ssh_tunnel",
        "make_default": True,
    }
    res = _api_request(settings, "POST", "/api/instances/launch", json_body=payload, timeout=60.0)
    inst = res["instance"]
    console.print(
        f"[green]Launched[/green] [bold]{inst['id']}[/bold] "
        f"({inst['num_gpus']}× {inst['gpu_name']} @ [green]${inst['dph_total']:.3f}/hr[/green])"
    )
    console.print(f"Status: {inst['status']} — {inst['status_detail']}")
    console.print(f"Tail logs: [cyan]uv run mh logs {inst['id']}[/cyan]")

    if wait:
        console.print("Waiting for container, model download, and /v1/models health check...")
        while True:
            time.sleep(5)
            data = _api_request(settings, "GET", "/api/instances")
            cur = next((i for i in data["instances"] if i["id"] == inst["id"]), None)
            if not cur:
                console.print("[red]Instance disappeared.[/red]")
                raise typer.Exit(code=1)
            console.print(f"  [{cur['status']}] {cur['status_detail']}")
            if cur["status"] == "ready":
                console.print(
                    f"[bold green]Ready![/bold green] OpenAI: {_server_url(settings)}/v1 · "
                    f"Anthropic: {_server_url(settings)}"
                )
                break
            if cur["status"] in ("stopped", "destroyed"):
                console.print(f"[red]Instance entered {cur['status']} state.[/red]")
                raise typer.Exit(code=1)


@app.command()
def status(
    all_instances: bool = typer.Option(False, "--all", "-a", help="Include destroyed instances"),
) -> None:
    """Show active remote GPU instances, spend, and idle countdowns."""
    settings = get_settings()
    data = _api_request(
        settings, "GET", "/api/instances", params={"include_destroyed": all_instances}
    )
    items = data.get("instances", [])
    if not items:
        console.print(
            "[dim]No instances found. Launch one with `uv run mh up qwen4-35b-a3b-fp8`.[/dim]"
        )
        return

    table = Table(title="Managed GPU Instances")
    table.add_column("ID", style="cyan")
    table.add_column("Model")
    table.add_column("GPU")
    table.add_column("Status")
    table.add_column("$/hr", justify="right")
    table.add_column("Est. Spend", justify="right")
    table.add_column("Idle Left")
    table.add_column("Default")

    for i in items:
        st = i["status"]
        color = {
            "ready": "green",
            "downloading": "yellow",
            "starting": "yellow",
            "launching": "cyan",
            "stopped": "dim",
            "destroyed": "red",
        }.get(st, "white")
        idle_str = (
            f"{_fmt_duration(i.get('idle_remaining_seconds'))} ({i['idle_action']})"
            if i.get("idle_remaining_seconds") is not None
            else ("off" if not i.get("idle_timeout_minutes") else f"{i['idle_timeout_minutes']}m")
        )
        table.add_row(
            i["id"],
            i["served_model_name"],
            f"{i['num_gpus']}× {i['gpu_name']}",
            f"[{color}]{st}[/{color}]",
            f"${i['dph_total']:.3f}",
            f"${i['estimated_cost_usd']:.3f}",
            idle_str,
            "★" if i.get("is_default") else "",
        )
    console.print(table)


@app.command()
def logs(
    instance_id: str = typer.Argument(..., help="Instance ID (from `mh status`)"),
    tail: int = typer.Option(150, "--tail", "-n", help="Number of log lines"),
    raw: bool = typer.Option(False, "--raw", help="Include repetitive Vast SSH daemon lines"),
) -> None:
    """Fetch recent container / model server logs for an instance."""
    settings = get_settings()
    res = _api_request(
        settings,
        "GET",
        f"/api/instances/{instance_id}/logs",
        params={"tail": tail, "filter_noise": not raw},
    )
    console.print(res.get("logs") or "", markup=False)


@app.command()
def bench(
    instance_id: str | None = typer.Argument(None, help="Instance ID (defaults to active GPU)"),
) -> None:
    """Run a quick live latency & tokens/sec benchmark against a ready GPU."""
    settings = get_settings()
    target_id = instance_id
    if not target_id:
        data = _api_request(settings, "GET", "/api/instances")
        ready = [i for i in data.get("instances", []) if i.get("status") == "ready"]
        if not ready:
            console.print("[yellow]No ready GPU instance found.[/yellow]")
            raise typer.Exit(code=1)
        inst = next((i for i in ready if i.get("is_default")), ready[0])
        target_id = inst["id"]

    res = _api_request(settings, "POST", f"/api/instances/{target_id}/benchmark", timeout=90.0)
    status_color = "green" if res.get("ok") else "red"
    console.print(
        Panel(
            f"Instance:   [cyan]{target_id}[/cyan]\n"
            f"Status:     [{status_color}]HTTP {res.get('status_code')}[/{status_color}]\n"
            f"TTFT:       [bold]{res.get('ttft_ms') or '—'} ms[/bold]\n"
            f"Throughput: [bold green]{res.get('tokens_per_sec') or '—'} tok/s[/bold green]\n"
            f"Tokens:     {res.get('prompt_tokens')} in / {res.get('completion_tokens')} out\n"
            f"Reasoning:  {'detected' if res.get('reasoning_detected') else 'none'}\n\n"
            f"[dim]{res.get('sample_text') or res.get('error') or ''}[/dim]",
            title="Live GPU Benchmark",
            border_style=status_color,
        )
    )


@app.command()
def stop(instance_id: str = typer.Argument(..., help="Instance ID to stop")) -> None:
    """Stop an instance (pauses GPU billing, keeps disk)."""
    settings = get_settings()
    res = _api_request(settings, "POST", f"/api/instances/{instance_id}/stop")
    console.print(f"[yellow]Stopped[/yellow] {res['instance']['id']}")


@app.command()
def start(instance_id: str = typer.Argument(..., help="Instance ID to resume")) -> None:
    """Resume a stopped instance."""
    settings = get_settings()
    res = _api_request(settings, "POST", f"/api/instances/{instance_id}/start")
    console.print(f"[green]Starting[/green] {res['instance']['id']}")


@app.command()
def down(
    instance_id: str | None = typer.Argument(None, help="Instance ID to destroy"),
    all_active: bool = typer.Option(False, "--all", help="Destroy ALL non-destroyed instances"),
) -> None:
    """Permanently destroy an instance ($0/hr)."""
    settings = get_settings()
    if all_active:
        data = _api_request(settings, "GET", "/api/instances")
        targets = [i["id"] for i in data.get("instances", [])]
        if not targets:
            console.print("[dim]No active instances to destroy.[/dim]")
            return
        for tid in targets:
            _api_request(settings, "DELETE", f"/api/instances/{tid}")
            console.print(f"[red]Destroyed[/red] {tid}")
        return

    if not instance_id:
        console.print("[red]Provide an instance_id or pass --all.[/red]")
        raise typer.Exit(code=1)

    res = _api_request(settings, "DELETE", f"/api/instances/{instance_id}")
    console.print(f"[red]Destroyed[/red] {res['instance']['id']} ($0/hr)")


@app.command()
def env() -> None:
    """Print copy-paste environment variables for Claude Code, Codex, and OpenAI agents."""
    settings = get_settings()
    base = _server_url(settings)
    console.print(
        Panel(
            f"[bold cyan]# One-command launchers (installed globally as `mh`)[/bold cyan]\n"
            f"mh run kolega-code\n"
            f"mh run claude\n"
            f"mh run codex\n"
            f"mh run opencode\n"
            f"mh run pi\n"
            f"mh run omp\n\n"
            f"[bold cyan]# Claude Code / Anthropic SDK[/bold cyan]\n"
            f"export ANTHROPIC_BASE_URL={base}\n"
            f"export ANTHROPIC_API_KEY=local-proxy\n"
            f"export ANTHROPIC_MODEL=qwen4-35b-a3b\n\n"
            f"[bold cyan]# OpenAI SDK / Cursor / OpenCode / Cline[/bold cyan]\n"
            f"export OPENAI_BASE_URL={base}/v1\n"
            f"export OPENAI_API_KEY=local-proxy\n"
            f"# Model name: default  (or qwen4-35b-a3b)",
            title="Agent Endpoint Snippets",
            border_style="cyan",
        )
    )


@app.command()
def agents() -> None:
    """Show installed coding agent CLIs that can be launched via `mh run`."""
    detected = detect_installed_agents()
    table = Table(title="Detected Coding Agents", show_header=True)
    table.add_column("Agent", style="cyan bold", no_wrap=True)
    table.add_column("Status")
    table.add_column("Binary")
    table.add_column("Launch Command")

    for name, binary in detected.items():
        table.add_row(
            name,
            "[green]INSTALLED[/green]" if binary else "[dim]NOT FOUND[/dim]",
            binary or "—",
            f"mh run {name}",
        )
    console.print(table)


@app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def run(
    ctx: typer.Context,
    agent: str = typer.Argument(
        ..., help="Agent to launch: claude, codex, kolega-code, opencode, pi, or omp"
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        "-m",
        help="Target model name, recipe ID, or instance ID (default: active GPU)",
    ),
    directory: Path | None = typer.Option(
        None, "--dir", "-C", help="Working directory / project path for the agent"
    ),
    style: str | None = typer.Option(
        None,
        "--style",
        help="Wire style for kolega-code: openai_chat, openai_responses, or anthropic",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Print the exact command and env vars without executing"
    ),
    force: bool = typer.Option(
        False, "--force", help="Launch even if no ready remote GPU is currently detected"
    ),
) -> None:
    """Launch Claude Code, Codex, or Kolega Code pre-wired to a spun-up remote model."""
    settings = get_settings()
    reg = RecipeRegistry(settings.recipes_dir)

    resolved_model = model or "default"
    context_length = 1048576
    max_output_tokens = 65536
    vision = True
    matched_inst: dict[str, Any] | None = None

    # Query running local daemon for active/ready instances
    instances: list[dict[str, Any]] = []
    daemon_reachable = False
    try:
        resp = httpx.get(f"{_server_url(settings)}/api/instances", timeout=2.5)
        if resp.status_code == 200:
            daemon_reachable = True
            instances = resp.json().get("instances", [])
    except Exception:
        daemon_reachable = False

    ready = [i for i in instances if i.get("status") == "ready"]

    if ready:
        if not model or model.lower() in ("default", "active", "auto"):
            matched_inst = next((i for i in ready if i.get("is_default")), ready[0])
        else:
            q = model.strip().lower()
            for inst in ready:
                if q in {
                    str(inst.get("id", "")).lower(),
                    str(inst.get("recipe_id", "")).lower(),
                    str(inst.get("served_model_name", "")).lower(),
                    str(inst.get("model_id", "")).lower(),
                }:
                    matched_inst = inst
                    break
            if matched_inst is None:
                matched_inst = next((i for i in ready if i.get("is_default")), ready[0])

    if matched_inst is not None:
        resolved_model = str(matched_inst["served_model_name"])
        recipe = reg.get(str(matched_inst.get("recipe_id") or ""))
        if recipe is not None:
            context_length = recipe.context_length
            max_output_tokens = recipe.max_output_tokens
            vision = recipe.vision
        live_ctx = matched_inst.get("actual_context_length") or matched_inst.get(
            "effective_context_length"
        )
        if isinstance(live_ctx, int) and live_ctx > 0:
            context_length = live_ctx
            max_output_tokens = min(max_output_tokens, max(4096, context_length // 2))
    else:
        # Try matching a local recipe so --dry-run or --force gets accurate context/vision metadata
        recipe = (
            reg.get(model)
            if model
            else (
                reg.get("qwen4-35b-a3b-fp8")
                or (reg.list_recipes()[0] if reg.list_recipes() else None)
            )
        )
        if recipe is not None:
            if not model or model == recipe.id:
                resolved_model = recipe.effective_served_model_name
            context_length = recipe.context_length
            max_output_tokens = recipe.max_output_tokens
            vision = recipe.vision

        if not dry_run and not force:
            if not daemon_reachable:
                console.print(
                    f"[red]Local proxy daemon is not running at {_server_url(settings)}.[/red]\n"
                    "Start it first with: [bold cyan]uv run mh serve[/bold cyan]\n"
                    "(Or pass [dim]--dry-run[/dim] to preview, or [dim]--force[/dim] to launch anyway.)"
                )
            else:
                console.print(
                    "[yellow]No ready remote GPU instance is currently running.[/yellow]\n"
                    "Spin one up first with: [bold cyan]uv run mh up qwen4-35b-a3b-fp8 --wait[/bold cyan]\n"
                    "(Or pass [dim]--dry-run[/dim] to preview, or [dim]--force[/dim] to launch anyway.)"
                )
            raise typer.Exit(code=1)

    extra_args = list(ctx.args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    cwd_str = str(directory.expanduser().resolve()) if directory else None

    try:
        spec = build_agent_launch(
            agent=agent,
            base_url=_server_url(settings),
            model=resolved_model,
            api_key=settings.proxy_api_key or "local-proxy",
            context_length=context_length,
            max_output_tokens=max_output_tokens,
            vision=vision,
            style=style,
            cwd=cwd_str,
            extra_args=extra_args,
        )
    except (ValueError, FileNotFoundError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    info_lines = [
        f"Agent:    [bold cyan]{spec.agent}[/bold cyan] ({spec.binary})",
        f"Model:    [bold green]{spec.model}[/bold green]"
        + (
            f" via {matched_inst['id']} ({matched_inst['num_gpus']}× {matched_inst['gpu_name']})"
            if matched_inst
            else " [dim](no active GPU verified)[/dim]"
        ),
        f"Proxy:    {_server_url(settings)} ({spec.protocol} · {spec.context_length:,} ctx)",
    ]
    if dry_run:
        if spec.config_file_update:
            info_lines.append(
                f"Config:   will merge 'model-hosting' provider into {spec.config_file_update[0]}"
            )
        info_lines.append(f"\n[dim]Command:[/dim]\n{spec.format_shell_preview()}")
        console.print(
            Panel("\n".join(info_lines), title="Dry Run · Agent Launch", border_style="cyan")
        )
        return

    spec.apply_config_updates()
    console.print(Panel("\n".join(info_lines), title="Launching Agent", border_style="green"))
    merged_env = os.environ.copy()
    merged_env.update(spec.env_overrides)
    if spec.cwd:
        os.chdir(spec.cwd)
    os.execvpe(spec.binary, spec.argv, merged_env)


if __name__ == "__main__":
    app()
