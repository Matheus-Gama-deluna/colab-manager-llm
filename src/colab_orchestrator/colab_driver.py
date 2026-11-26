"""Async wrapper around Google's official google-colab-cli (no shell=True)."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import os
import re
import shlex
import sys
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


class ColabAllocationRejected(ColabDriverError):
    """Colab explicitly rejected the allocation before assigning a runtime."""


@dataclass(frozen=True)
class SessionAssignment:
    name: str
    endpoint: str


_SESSION_LINE = re.compile(r"^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:", re.MULTILINE)
_NO_SESSIONS = "No active sessions found on server."


def parse_usage_output(output: str) -> UsageSnapshot:
    """Best-effort parser for `colab usage` output across CLI versions."""
    balance: Optional[float] = None
    rate: Optional[float] = None

    number = r"([+-]?[0-9]+(?:\.[0-9]+)?)"
    balance_patterns = [
        rf"^\s*(?:Current balance|Balance|Available(?: compute units)?|Remaining(?: compute units)?|Compute units remaining)[ \t]*[:=][ \t]*{number}",
        rf"^\s*{number}[ \t]*(?:CU|compute units?)[ \t]+(?:remaining|available)\b",
    ]
    rate_patterns = [
        rf"^\s*(?:Usage rate|Rate|Current burn rate|Consumption rate)[ \t]*[:=][ \t]*{number}[ \t]*(?:CU|units?)?[ \t]*/[ \t]*h",
        rf"^\s*{number}\s*(?:CU|compute units?)\s*/\s*(?:hr|hour|h)\b",
    ]

    for pat in balance_patterns:
        match = re.search(pat, output, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            balance = float(match.group(1))
            break

    for pat in rate_patterns:
        match = re.search(pat, output, flags=re.IGNORECASE | re.MULTILINE)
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
    assignments = _SESSION_LINE.findall(output)
    if assignments:
        return [name for name, _ in assignments if name != "?"]
    if _NO_SESSIONS in output:
        return []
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
        if settings.colab_auth not in {"oauth2", "adc"}:
            raise ValueError("COLAB_AUTH deve ser oauth2 ou adc.")
        self._auth_args = ["--auth=adc"] if settings.colab_auth == "adc" else []
        self._tunnel_proc: Optional[asyncio.subprocess.Process] = None
        self._ssh_bridge: Optional[asyncio.Server] = None
        self._ssh_relay: Optional[asyncio.Task[None]] = None
        self._ssh_bridge_error = ""
        self._dry_sessions: set[str] = set()

    async def _run_cli(
        self,
        args: list[str],
        timeout: int = 180,
        stdin_text: Optional[str] = None,
    ) -> CommandResult:
        cmd = [self.settings.colab_cli_bin, *self._auth_args, *args]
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
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            await proc.wait()
            if isinstance(exc, asyncio.CancelledError):
                raise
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

    async def list_assignments(self) -> list[SessionAssignment]:
        if self.settings.dry_run:
            return [SessionAssignment(name, f"dry:{name}") for name in sorted(self._dry_sessions)]
        result = await self._run_cli(["sessions"], timeout=30)
        if result.returncode != 0:
            raise ColabDriverError("O CLI não confirmou a lista de runtimes.")
        output = result.stdout.strip()
        assignments = [SessionAssignment(name, endpoint) for name, endpoint in _SESSION_LINE.findall(output)]
        data_lines = [line for line in output.splitlines() if line.strip()]
        if assignments and len(assignments) == len(data_lines):
            return assignments
        if data_lines in ([_NO_SESSIONS], [f"[colab] {_NO_SESSIONS}"]):
            return []
        raise ColabDriverError("Formato inesperado de colab sessions; a liberação não pode ser confirmada.")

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

    async def create_runtime(self, session_name: str, gpu: str, high_mem: Optional[bool] = None) -> str:
        if self.settings.dry_run:
            await asyncio.sleep(0.1)
            self._dry_sessions.add(session_name)
            return f"DRY_RUN runtime {session_name} ({gpu}) created"

        if high_mem is None:
            high_mem = self.settings.colab_high_mem
        self._ssh_identity()
        args = ["new", "-s", session_name, "--gpu", gpu.upper()]
        if high_mem and gpu.upper() in {"T4", "A100"}:
            args.append("--high-mem")
        res = await self._run_cli(args, timeout=180)
        if res.returncode != 0:
            detail = res.stderr.strip() or res.stdout.strip()
            rejection = ("allocation refused", "backend rejected accelerator", "too many active sessions")
            error = ColabAllocationRejected if any(item in detail.lower() for item in rejection) else ColabDriverError
            raise error(f"Falha ao provisionar {gpu}: {detail}")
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
            ["exec", "-s", session_name, "--timeout", "0"],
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

        # CLI 0.8.0 resolves an existing assignment in cmd mode rather than allocating on reconnect.
        cli = self.settings.colab_cli_bin
        proxy_cli = [cli]
        if sys.platform == "win32":
            # Use the CLI module directly in this venv to match Colab's Windows ProxyCommand.
            python = Path(sys.executable)
            if Path(cli).resolve().parent == python.resolve().parent:
                proxy_cli = [sys.executable, "-m", "colab_cli.cli"]
        identity = self._ssh_identity()
        proxy_args = [
            *proxy_cli, *self._auth_args, "ssh", "-s", session_name,
            "--proxy-mode", "--colab-internal-mode", "cmd",
        ]
        if identity:
            proxy_args.extend(["--identity", str(identity)])
        if sys.platform == "win32":
            # OpenSSH for Windows may stall when it owns the ProxyCommand pipes.
            port = await self._start_ssh_bridge(proxy_args)
            connection = ["-p", str(port), "root@127.0.0.1"]
        else:
            connection = ["-o", f"ProxyCommand={shlex.join(proxy_args)}", f"root@{session_name}"]
        logging_args = ["-E", self.settings.colab_ssh_log, "-o", "LogLevel=DEBUG1"] if self.settings.colab_ssh_log else []
        ssh_cmd = [
            "ssh",
            *logging_args,
            *(["-o", "IdentitiesOnly=yes", "-i", str(identity)] if identity else []),
            "-N",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=25",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            f"UserKnownHostsFile={os.devnull}",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ExitOnForwardFailure=yes",
            "-L",
            f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
            *connection,
        ]
        try:
            self._tunnel_proc = await asyncio.create_subprocess_exec(
                *ssh_cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.sleep(1.5)
            if error := await self.tunnel_exit_error():
                raise ColabDriverError(error)
        except (Exception, asyncio.CancelledError):
            await self.stop_ssh_tunnel()
            raise

    def _ssh_identity(self) -> Optional[Path]:
        configured = self.settings.colab_ssh_identity.strip()
        if not configured:
            return None
        private = Path(configured).expanduser().resolve()
        if not private.is_file() or not private.with_name(private.name + ".pub").is_file():
            raise ColabDriverError("COLAB_SSH_IDENTITY precisa apontar para uma chave privada acompanhada do arquivo .pub.")
        return private

    async def _start_ssh_bridge(self, proxy_args: list[str]) -> int:
        self._ssh_bridge_error = ""

        def connected(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            if self._ssh_relay is not None:
                writer.close()
                return
            server.close()
            self._ssh_relay = asyncio.create_task(self._relay_ssh(reader, writer, proxy_args))

        server = await asyncio.start_server(connected, "127.0.0.1", 0)
        self._ssh_bridge = server
        return server.sockets[0].getsockname()[1]

    async def _relay_ssh(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, proxy_args: list[str],
    ) -> None:
        process = None
        upstream = None
        diagnostic = None
        try:
            process = await asyncio.create_subprocess_exec(
                *proxy_args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            async def copy_to_proxy() -> None:
                try:
                    while chunk := await reader.read(16384):
                        process.stdin.write(chunk)
                        await process.stdin.drain()
                except ConnectionError:
                    pass
                finally:
                    process.stdin.close()

            async def collect_errors() -> None:
                tail = b""
                while chunk := await process.stderr.read(4096):
                    tail = (tail + chunk)[-1000:]
                    self._ssh_bridge_error = tail.decode("utf-8", errors="replace").strip()

            upstream = asyncio.create_task(copy_to_proxy())
            diagnostic = asyncio.create_task(collect_errors())
            while chunk := await process.stdout.read(16384):
                writer.write(chunk)
                await writer.drain()
        except OSError as exc:
            self._ssh_bridge_error = str(exc)
        finally:
            writer.close()
            if upstream is not None:
                upstream.cancel()
                await asyncio.gather(upstream, return_exceptions=True)
            if process is not None:
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.kill()
                # Drain the process pipes even when the TCP side disconnected.
                await process.stdout.read()
                await process.wait()
            if diagnostic is not None:
                await diagnostic

    async def tunnel_exit_error(self) -> Optional[str]:
        process = self._tunnel_proc
        if process is None or process.returncode is None:
            return None
        _, stderr = await process.communicate()
        detail = stderr.decode("utf-8", errors="replace").strip()[-1000:]
        if self.settings.colab_ssh_log:
            try:
                with Path(self.settings.colab_ssh_log).open("rb") as log:
                    log.seek(max(0, os.fstat(log.fileno()).st_size - 4096))
                    last = log.read().decode("utf-8", errors="replace").strip().splitlines()
                if last and re.search(r"Permission denied|timed out|cannot |failed", last[-1], re.IGNORECASE):
                    detail = f"{detail} {last[-1]}".strip()
            except OSError:
                pass
        hint = ""
        if "permission denied (publickey)" in detail.lower():
            hint = " Use uma identidade SSH que o serviço consiga assinar pelo agente SSH ou configure COLAB_SSH_IDENTITY."
        return f"O túnel SSH encerrou (código {process.returncode}). {detail} {self._ssh_bridge_error}{hint}".strip()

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
        if self._ssh_bridge is not None:
            self._ssh_bridge.close()
        if self._ssh_relay is not None:
            self._ssh_relay.cancel()
            await asyncio.gather(self._ssh_relay, return_exceptions=True)
            self._ssh_relay = None
        if self._ssh_bridge is not None:
            await self._ssh_bridge.wait_closed()
            self._ssh_bridge = None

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
