"""Lightweight macOS desktop notifications via osascript (no external deps)."""

from __future__ import annotations

import asyncio
import logging
import platform
import shutil

logger = logging.getLogger(__name__)


def _escape_applescript(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


async def send_desktop_notification(
    title: str,
    message: str,
    subtitle: str = "",
    *,
    enabled: bool = True,
) -> bool:
    """Send a non-blocking macOS desktop notification; safely no-ops elsewhere."""
    if not enabled or platform.system() != "Darwin":
        return False
    osascript = shutil.which("osascript")
    if not osascript:
        return False

    t = _escape_applescript(title)
    m = _escape_applescript(message)
    if subtitle:
        s = _escape_applescript(subtitle)
        script = f'display notification "{m}" with title "{t}" subtitle "{s}"'
    else:
        script = f'display notification "{m}" with title "{t}"'

    try:
        proc = await asyncio.create_subprocess_exec(
            osascript,
            "-e",
            script,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(proc.wait(), timeout=3.0)
        return proc.returncode == 0
    except Exception as exc:
        logger.debug("Desktop notification skipped: %s", exc)
        return False
