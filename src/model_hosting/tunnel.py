"""Async SSH port-forward tunnel manager and remote log tailer."""

from __future__ import annotations

import asyncio
import logging
import socket
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _base_ssh_args(ssh_host: str, ssh_port: int, ssh_key_path: str = "") -> list[str]:
    args = [
        "ssh",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-p",
        str(ssh_port),
    ]
    if ssh_key_path:
        expanded = str(Path(ssh_key_path).expanduser())
        args.extend(["-i", expanded])
    return args


@dataclass
class TunnelInfo:
    instance_id: str
    local_port: int
    remote_port: int
    ssh_host: str
    ssh_port: int
    process: asyncio.subprocess.Process


class SSHTunnelManager:
    """Maintains encrypted SSH local port-forwards to Vast.ai instances."""

    def __init__(self, ssh_key_path: str = "") -> None:
        self.ssh_key_path = ssh_key_path
        self._tunnels: dict[str, TunnelInfo] = {}

    def is_alive(self, instance_id: str) -> bool:
        info = self._tunnels.get(instance_id)
        return info is not None and info.process.returncode is None

    def get_local_port(self, instance_id: str) -> int | None:
        info = self._tunnels.get(instance_id)
        if info and info.process.returncode is None:
            return info.local_port
        return None

    async def ensure_tunnel(
        self,
        instance_id: str,
        ssh_host: str,
        ssh_port: int,
        remote_port: int,
        preferred_local_port: int | None = None,
    ) -> int:
        existing = self._tunnels.get(instance_id)
        if (
            existing is not None
            and existing.process.returncode is None
            and existing.ssh_host == ssh_host
            and existing.ssh_port == ssh_port
            and existing.remote_port == remote_port
        ):
            return existing.local_port

        await self.close_tunnel(instance_id)

        local_port = preferred_local_port or pick_free_port()
        cmd = [
            *_base_ssh_args(ssh_host, ssh_port, self.ssh_key_path),
            "-N",
            "-o",
            "ExitOnForwardFailure=yes",
            "-L",
            f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
            f"root@{ssh_host}",
        ]
        logger.info(
            "Starting SSH tunnel for %s: 127.0.0.1:%s -> %s:%s (remote:%s)",
            instance_id,
            local_port,
            ssh_host,
            ssh_port,
            remote_port,
        )
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        # Brief wait to catch immediate bind/auth failures
        await asyncio.sleep(0.4)
        if proc.returncode is not None:
            stderr = ""
            if proc.stderr is not None:
                stderr = (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"SSH tunnel exited immediately (code={proc.returncode}): {stderr or 'unknown error'}"
            )

        self._tunnels[instance_id] = TunnelInfo(
            instance_id=instance_id,
            local_port=local_port,
            remote_port=remote_port,
            ssh_host=ssh_host,
            ssh_port=ssh_port,
            process=proc,
        )
        return local_port

    async def close_tunnel(self, instance_id: str) -> None:
        info = self._tunnels.pop(instance_id, None)
        if info is None:
            return
        if info.process.returncode is None:
            info.process.terminate()
            try:
                await asyncio.wait_for(info.process.wait(), timeout=3.0)
            except TimeoutError:
                info.process.kill()
                await info.process.wait()

    async def close_all(self) -> None:
        for instance_id in list(self._tunnels.keys()):
            await self.close_tunnel(instance_id)

    async def tail_remote_log(
        self,
        ssh_host: str,
        ssh_port: int,
        tail: int = 200,
        log_path: str = "/var/log/model-server.log",
    ) -> str | None:
        cmd = [
            *_base_ssh_args(ssh_host, ssh_port, self.ssh_key_path),
            f"root@{ssh_host}",
            f"if [ -f {log_path} ]; then tail -n {int(tail)} {log_path}; else echo '[waiting for model-server.log]'; fi",
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=8.0)
            if proc.returncode == 0:
                return stdout.decode("utf-8", errors="replace")
        except Exception as exc:
            logger.debug("Remote SSH log tail failed: %s", exc)
        return None
