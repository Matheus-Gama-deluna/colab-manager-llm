"""Unit tests for google-colab-cli output parsers."""

from __future__ import annotations

import asyncio
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from colab_orchestrator.colab_driver import ColabDriver, parse_sessions_output, parse_usage_output
from colab_orchestrator.config import Settings


class TestColabDriverParsers(unittest.TestCase):
    def test_parse_usage_output(self) -> None:
        sample = """
        Subscription: Google AI Pro
        Compute units remaining: 142.5 CU
        Current burn rate: 1.85 CU/h
        """
        snap = parse_usage_output(sample)
        self.assertAlmostEqual(snap.balance_cu or 0.0, 142.5)
        self.assertAlmostEqual(snap.burn_rate_cu_per_hour or 0.0, 1.85)

    def test_parse_sessions_output(self) -> None:
        sample = """
        NAME                GPU   STATUS
        ---                 ---   ---
        colab-llm-worker    L4    running
        experiment-2        T4    running
        """
        sessions = parse_sessions_output(sample)
        self.assertEqual(sessions, ["colab-llm-worker", "experiment-2"])


class TestColabDriverAllocation(unittest.IsolatedAsyncioTestCase):
    async def test_standard_ram_uses_the_reference_t4_shape(self) -> None:
        driver = ColabDriver(Settings(colab_high_mem=False))
        driver._run_cli = AsyncMock(return_value=SimpleNamespace(returncode=0, stdout="created"))
        await driver.create_runtime("reference", "T4")
        driver._run_cli.assert_awaited_once_with(["new", "-s", "reference", "--gpu", "T4"], timeout=180)


    async def test_windows_ssh_uses_loopback_bridge(self) -> None:
        cli = r"C:\Colab Tools\colab.exe"
        driver = ColabDriver(Settings(colab_cli_bin=cli))
        spawn = AsyncMock(return_value=SimpleNamespace(returncode=None))
        bridge = AsyncMock(return_value=18181)
        with (
            patch.object(driver, "_start_ssh_bridge", new=bridge),
            patch("colab_orchestrator.colab_driver.sys.platform", "win32"),
            patch("colab_orchestrator.colab_driver.asyncio.create_subprocess_exec", new=spawn),
            patch("colab_orchestrator.colab_driver.asyncio.sleep", new=AsyncMock()),
        ):
            await driver.start_ssh_tunnel("reference", 8181, 8081)
        bridge.assert_awaited_once_with([
            cli, "ssh", "-s", "reference", "--proxy-mode", "--colab-internal-mode", "cmd",
        ])
        self.assertEqual(spawn.call_args.args[-3:], ("-p", "18181", "root@127.0.0.1"))
        self.assertIn("127.0.0.1:8181:127.0.0.1:8081", spawn.call_args.args)

    async def test_adc_precedes_the_cli_subcommand(self) -> None:
        driver = ColabDriver(Settings(colab_auth="adc"))
        process = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"ok", b"")))
        spawn = AsyncMock(return_value=process)
        with patch("colab_orchestrator.colab_driver.asyncio.create_subprocess_exec", new=spawn):
            result = await driver._run_cli(["sessions"])
        self.assertEqual(result.stdout, "ok")
        self.assertEqual(spawn.call_args.args, ("colab", "--auth=adc", "sessions"))

    async def test_ssh_bridge_preserves_binary_data_and_closes(self) -> None:
        driver = ColabDriver(Settings())
        # Python's buffered streams preserve the bytes even under Windows pipe redirection.
        command = [sys.executable, "-u", "-c",
                   "import os, sys; sys.stdout.buffer.write(os.read(sys.stdin.buffer.fileno(), 5))"]
        port = await driver._start_ssh_bridge(command)
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            payload = b"\x00\x1a\r\n\xff"
            writer.write(payload)
            await writer.drain()
            self.assertEqual(await asyncio.wait_for(reader.readexactly(5), 5), payload)
            writer.close()
            await writer.wait_closed()
        finally:
            await asyncio.wait_for(driver.stop_ssh_tunnel(), 5)


if __name__ == "__main__":
    unittest.main()
