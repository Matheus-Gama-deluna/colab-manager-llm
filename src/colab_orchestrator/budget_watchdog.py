"""Background watchdog enforcing Scale-to-Zero Idle TTL and Compute Units Hard Cap."""

from __future__ import annotations

import asyncio
import time
from typing import Optional

from colab_orchestrator.orchestrator import Orchestrator, RuntimeStatus


class BudgetWatchdog:
    def __init__(self, orchestrator: Orchestrator) -> None:
        self.orchestrator = orchestrator
        self._task: Optional[asyncio.Task[None]] = None
        self._last_usage_poll: float = 0.0

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def run_once(self) -> None:
        now = time.time()
        settings = self.orchestrator.settings
        cfg = self.orchestrator.repo.get_config()
        state = self.orchestrator.state

        if now - self._last_usage_poll >= settings.usage_poll_interval_seconds:
            await self.orchestrator.refresh_usage()
            self._last_usage_poll = now

        if state.status == RuntimeStatus.DRAINING:
            await self.orchestrator.stop_runtime(reason="nova tentativa de liberação", retry_only=True)
            return

        if state.status != RuntimeStatus.READY:
            return

        # 1. Hard Cap protection
        if (
            state.usage_balance_cu is not None
            and state.usage_balance_cu < cfg.cu_hard_cap_min_balance
        ):
            await self.orchestrator.stop_runtime(
                reason=f"hard_cap_reached ({state.usage_balance_cu:.1f} < {cfg.cu_hard_cap_min_balance:.1f} CU)",
                expected_start=state.started_at,
            )
            return

        # 2. Idle Scale-to-Zero per GPU type
        if state.in_flight_requests == 0 and state.last_activity_ts > 0 and state.locked_until_ts <= now:
            idle_seconds = now - state.last_activity_ts
            ttl_seconds = cfg.idle_ttl_seconds_for_gpu(state.active_gpu or "L4")
            if idle_seconds >= ttl_seconds:
                await self.orchestrator.stop_runtime(
                    reason=f"idle_ttl_exceeded ({int(idle_seconds)}s >= {ttl_seconds}s on {state.active_gpu})",
                    expected_start=state.started_at,
                )

    async def _loop(self) -> None:
        while True:
            try:
                await self.run_once()
            except Exception as exc:
                self.orchestrator.repo.add_event(
                    "ERROR",
                    "watchdog",
                    f"Erro no ciclo do watchdog: {exc}",
                )
            await asyncio.sleep(self.orchestrator.settings.watchdog_interval_seconds)
