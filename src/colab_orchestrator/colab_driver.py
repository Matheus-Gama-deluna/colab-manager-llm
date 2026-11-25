"""Async wrapper around Google's official google-colab-cli (no shell=True)."""

from __future__ import annotations

import asyncio
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from colab_orchestrator.config import Settings


@dataclass
class UsageSnapshot:
    balance_cu: Optional[float] = None
    burn_rate_cu_per_hour: Optional[float] = None
    raw_output: str = ""


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


class ColabDriverError(RuntimeError):
    """Raised when a google-colab-cli operation fails."""


def parse_usage_output(output: str) -> UsageSnapshot:
    """Best-effort parser for `colab usage` output across CLI versions."""
    balance: Optional[float] = None
    rate: Optional[float] = None

    balance_patterns = [
        r"(?:balance|available|remaining|compute units?)[^0-9]*([0-9]+(?:\.[0-9]+)?)",
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:cu|compute units?)\b",
    ]
    rate_patterns = [
        r"(?:rate|burn|consumption)[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*(?:cu|units?)?\s*/\s*h",
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:cu|compute units?)\s*/\s*(?:hr|hour|h)\b",
    ]

    for pat in balance_patterns:
        match = re.search(pat, output, flags=re.IGNORECASE)
        if match:
            balance = float(match.group(1))
            break

    for pat in rate_patterns:
        match = re.search(pat, output, flags=re.IGNORECASE)
        if match:
            rate = float(match.group(1))
            break

    return UsageSnapshot(
        balance_cu=balance,
        burn_rate_cu_per_hour=rate,
        raw_output=output.strip(),
    )


def parse_sessions_output(output: str) -> list[str]:
    """Extract active session names from `colab sessions` output."""
    sessions: list[str] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if lower.startswith(("name", "session", "---", "no active", "id ")):
            continue
        first_token = line.split()[0].strip("|,:")
        if first_token and re.match(r"^[a-zA-Z0-9._-]+$", first_token):
            sessions.append(first_token)
    return sessions


class ColabDriver:
    """Manages Colab runtime lifecycle and SSH port-forwarding tunnel via google-colab-cli."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._tunnel_proc: Optional[asyncio.subprocess.Process] = None
        self._dry_sessions: set[str] = set()

    async def _run_cli(
        self,
        args: list[str],
        timeout: int = 180,
        stdin_text: Optional[str] = None,
    ) -> CommandResult:
        cmd = [self.settings.colab_cli_bin, *args]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(stdin_text.encode("utf-8") if stdin_text else None),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise ColabDriverError(f"Timeout ({timeout}s) running: {' '.join(cmd)}") from exc

        return CommandResult(
            returncode=proc.returncode or 0,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
        )

    async def list_sessions(self) -> list[str]:
        if self.settings.dry_run:
            return sorted(self._dry_sessions)
        res = await self._run_cli(["sessions"], timeout=30)
        if res.returncode != 0:
            raise ColabDriverError(f"colab sessions failed: {res.stderr.strip() or res.stdout.strip()}")
        return parse_sessions_output(res.stdout)

    async def get_usage(self) -> UsageSnapshot:
        if self.settings.dry_run:
            return UsageSnapshot(
                balance_cu=185.0,
                burn_rate_cu_per_hour=1.65 if self._dry_sessions else 0.0,
                raw_output="DRY_RUN: 185.0 compute units remaining (1.65 CU/h)",
            )
        res = await self._run_cli(["usage"], timeout=30)
        if res.returncode != 0:
            raise ColabDriverError(f"colab usage failed: {res.stderr.strip() or res.stdout.strip()}")
        return parse_usage_output(res.stdout + "\n" + res.stderr)

    async def create_runtime(self, session_name: str, gpu: str, high_mem: bool = True) -> str:
        if self.settings.dry_run:
            await asyncio.sleep(0.1)
            self._dry_sessions.add(session_name)
            return f"DRY_RUN runtime {session_name} ({gpu}) created"

        args = ["new", "-s", session_name, "--gpu", gpu.upper()]
        if high_mem and gpu.upper() in {"T4", "A100"}:
            args.append("--high-mem")
        res = await self._run_cli(args, timeout=180)
        if res.returncode != 0:
            raise ColabDriverError(
                f"Failed to provision {gpu}: {res.stderr.strip() or res.stdout.strip()}"
            )
        return res.stdout.strip()

    async def upload_text_file(self, session_name: str, remote_path: str, content: str) -> None:
        if self.settings.dry_run:
            return
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
        try:
            res = await self._run_cli(
                ["upload", "-s", session_name, str(tmp_path), remote_path],
                timeout=60,
            )
            if res.returncode != 0:
                raise ColabDriverError(
                    f"Upload to {remote_path} failed: {res.stderr.strip() or res.stdout.strip()}"
                )
        finally:
            tmp_path.unlink(missing_ok=True)

    async def exec_python(self, session_name: str, code: str, timeout: int = 300) -> str:
        if self.settings.dry_run:
            await asyncio.sleep(0.1)
            return "DRY_RUN exec ok"
        res = await self._run_cli(
            ["exec", "-s", session_name],
            timeout=timeout,
            stdin_text=code,
        )
        if res.returncode != 0:
            raise ColabDriverError(
                f"colab exec failed: {res.stderr.strip() or res.stdout.strip()}"
            )
        return res.stdout.strip()

    async def start_ssh_tunnel(
        self,
        session_name: str,
        local_port: int,
        remote_port: int,
    ) -> None:
        """Open a private loopback SSH tunnel using `colab ssh --proxy-mode` as ProxyCommand."""
        await self.stop_ssh_tunnel()
        if self.settings.dry_run:
            return

        proxy_cmd = f"{self.settings.colab_cli_bin} ssh -s {session_name} --proxy-mode"
        ssh_cmd = [
            "ssh",
            "-N",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "-L",
            f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
            f"root@{session_name}",
        ]
        self._tunnel_proc = await asyncio.create_subprocess_exec(
            *ssh_cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.sleep(1.5)
        if self._tunnel_proc.returncode is not None:
            _, stderr_b = await self._tunnel_proc.communicate()
            raise ColabDriverError(
                f"SSH tunnel exited immediately: {stderr_b.decode('utf-8', errors='replace').strip()}"
            )

    def is_tunnel_alive(self) -> bool:
        if self.settings.dry_run:
            return bool(self._dry_sessions)
        return self._tunnel_proc is not None and self._tunnel_proc.returncode is None

    async def stop_ssh_tunnel(self) -> None:
        if self._tunnel_proc is not None:
            if self._tunnel_proc.returncode is None:
                self._tunnel_proc.terminate()
                try:
                    await asyncio.wait_for(self._tunnel_proc.wait(), timeout=5)
                except asyncio.TimeoutError:
                    self._tunnel_proc.kill()
                    await self._tunnel_proc.wait()
            self._tunnel_proc = None

    async def stop_runtime(self, session_name: str) -> None:
        await self.stop_ssh_tunnel()
        if self.settings.dry_run:
            self._dry_sessions.discard(session_name)
            return
        res = await self._run_cli(["stop", "-s", session_name], timeout=60)
        if res.returncode != 0 and "not found" not in (res.stderr + res.stdout).lower():
            raise ColabDriverError(
                f"colab stop failed: {res.stderr.strip() or res.stdout.strip()}"
            )
