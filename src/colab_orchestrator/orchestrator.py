"""Core runtime orchestrator: state machine, GPU fallback, Session Lock, and wake policies."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Optional

import httpx

from colab_orchestrator.bootstrap_builder import (
    WORKER_ERROR,
    WORKER_STARTED, build_llama_swap_yaml,
    build_worker_bootstrap_script,
)
from colab_orchestrator.colab_driver import (
    ColabAllocationRejected, ColabDriver, ColabDriverError, SessionAssignment, UsageSnapshot,
)
from colab_orchestrator.config import Settings
from colab_orchestrator.db import ManagedRuntime, ModelProfile, Repository, utc_now_iso


class RuntimeStatus(str, Enum):
    SLEEPING = "SLEEPING"
    PROVISIONING = "PROVISIONING"
    BOOTSTRAPPING = "BOOTSTRAPPING"
    READY = "READY"
    DRAINING = "DRAINING"
    ERROR = "ERROR"


class BudgetCapExceededError(RuntimeError):
    """Raised when Compute Units balance is below the configured Hard Cap."""


class SessionLockConflictError(RuntimeError):
    """Raised when another client tries to swap the model while a session lock is active."""


@dataclass
class RuntimeSnapshot:
    status: RuntimeStatus = RuntimeStatus.SLEEPING
    active_profile_slug: Optional[str] = None
    active_gpu: Optional[str] = None
    session_name: str = "colab-llm-worker"
    last_activity_ts: float = 0.0
    started_at: Optional[str] = None
    last_error: Optional[str] = None
    in_flight_requests: int = 0
    locked_session_id: Optional[str] = None
    locked_until_ts: float = 0.0
    usage_balance_cu: Optional[float] = None
    usage_burn_rate: Optional[float] = None
    usage_updated_at: Optional[str] = None


class Orchestrator:
    """Coordinates ephemeral Colab runtimes, budget guardrails, and KV-cache session locks."""

    def __init__(
        self,
        settings: Settings,
        repo: Repository,
        driver: ColabDriver,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.driver = driver
        self.state = RuntimeSnapshot(session_name=settings.colab_session_name)
        self._lifecycle_lock = asyncio.Lock()
        self._wake_task: Optional[asyncio.Task[None]] = None
        self._closing = False

    @property
    def upstream_base_url(self) -> str:
        return f"http://127.0.0.1:{self.settings.tunnel_local_port}"

    def get_status_dict(self) -> dict[str, Any]:
        cfg = self.repo.get_config()
        now = time.time()
        idle_seconds = (
            int(max(0.0, now - self.state.last_activity_ts))
            if self.state.status == RuntimeStatus.READY and self.state.last_activity_ts > 0
            else 0
        )
        ttl_seconds = (
            cfg.idle_ttl_seconds_for_gpu(self.state.active_gpu or "L4")
            if self.state.active_gpu
            else cfg.idle_ttl_seconds_for_gpu("L4")
        )
        lock_remaining = max(0, int(self.state.locked_until_ts - now))
        return {
            "status": self.state.status.value,
            "active_profile_slug": self.state.active_profile_slug,
            "active_gpu": self.state.active_gpu,
            "session_name": self.state.session_name,
            "tunnel_alive": self.driver.is_tunnel_alive(),
            "in_flight_requests": self.state.in_flight_requests,
            "idle_seconds": idle_seconds,
            "idle_ttl_seconds": ttl_seconds,
            "session_lock": {
                "active": lock_remaining > 0,
                "session_id": self.state.locked_session_id if lock_remaining > 0 else None,
                "remaining_seconds": lock_remaining,
            },
            "usage": {
                "balance_cu": self.state.usage_balance_cu,
                "burn_rate_cu_per_hour": self.state.usage_burn_rate,
                "updated_at": self.state.usage_updated_at,
                "hard_cap_min_balance": cfg.cu_hard_cap_min_balance,
            },
            "started_at": self.state.started_at,
            "last_error": self.state.last_error,
            "dry_run": self.settings.dry_run,
        }

    async def reconcile_on_startup(self) -> None:
        self.state.status = RuntimeStatus.DRAINING
        try:
            await self.stop_runtime("reconciliação no startup")
        except Exception as exc:
            self.state.last_error = str(exc)
            self.repo.add_event("WARNING", "orchestrator", f"Reconciliação pendente: {exc}")
        await self.refresh_usage()

    @staticmethod
    def _named_assignment(assignments: list[SessionAssignment], name: str) -> Optional[SessionAssignment]:
        matches = [entry for entry in assignments if entry.name == name]
        if len(matches) > 1:
            raise ColabDriverError(f"Mais de um runtime usa o nome {name!r}.")
        return matches[0] if matches else None

    async def refresh_usage(self) -> Optional[UsageSnapshot]:
        try:
            snapshot = await self.driver.get_usage()
            if snapshot.balance_cu is None or not math.isfinite(snapshot.balance_cu):
                raise ColabDriverError("Saldo de CUs indisponível na resposta do CLI.")
            self.state.usage_balance_cu = snapshot.balance_cu
            self.state.usage_burn_rate = snapshot.burn_rate_cu_per_hour
            self.state.usage_updated_at = utc_now_iso()
            return snapshot
        except Exception as exc:
            self.repo.add_event("WARNING", "budget", f"Falha ao consultar colab usage: {exc}")
            return None

    def check_known_budget(self) -> None:
        minimum = self.repo.get_config().cu_hard_cap_min_balance
        balance = self.state.usage_balance_cu
        if balance is not None and balance < minimum:
            raise BudgetCapExceededError(f"Saldo de {balance:.1f} CU abaixo do Hard Cap de {minimum:.1f} CU.")

    async def _check_allocation_budget(self) -> None:
        if not self.settings.dry_run or self.state.usage_balance_cu is None:
            if await self.refresh_usage() is None:
                raise BudgetCapExceededError("Saldo de CUs sem confirmação recente. Provisionamento suspenso.")
        self.check_known_budget()

    def acquire_or_validate_session_lock(self, session_id: Optional[str]) -> None:
        ttl = self.repo.get_config().session_lock_ttl_minutes
        if ttl <= 0:
            return
        now = time.time()
        if self.state.locked_until_ts > now and self.state.locked_session_id != session_id:
            raise SessionLockConflictError(
                f"GPU reservada por outra sessão por mais {math.ceil(self.state.locked_until_ts - now)}s."
            )
        if session_id:
            self.state.locked_session_id = session_id
            self.state.locked_until_ts = now + ttl * 60

    def release_session_lock(self) -> None:
        self.state.locked_session_id = None
        self.state.locked_until_ts = 0.0

    def mark_activity(self) -> None:
        self.state.last_activity_ts = time.time()

    def can_serve(self, slug: str) -> bool:
        return (
            not self._closing and self.state.status == RuntimeStatus.READY
            and self.state.active_profile_slug == slug and self.driver.is_tunnel_alive()
        )

    def trigger_background_wake(self, profile_slug: Optional[str] = None) -> None:
        if self._closing or self.state.status in {
            RuntimeStatus.PROVISIONING, RuntimeStatus.BOOTSTRAPPING, RuntimeStatus.DRAINING,
        }:
            return
        if self._wake_task and not self._wake_task.done():
            return
        self._wake_task = asyncio.create_task(self._background_wake(profile_slug))

    async def _background_wake(self, profile_slug: Optional[str]) -> None:
        try:
            await self.ensure_ready(profile_slug)
        except Exception as exc:
            self.repo.add_event("WARNING", "orchestrator", f"Aquecimento pendente: {exc}")

    async def _connect_tunnel(self, name: str) -> None:
        tracked = self.repo.get_managed_runtime(self.settings.dry_run)
        current = self._named_assignment(await self.driver.list_assignments(), name)
        if not tracked or not current or current.endpoint != tracked.endpoint:
            raise ColabDriverError("O túnel requer um runtime identificado pelo gerenciador.")
        await self.driver.start_ssh_tunnel(
            name, local_port=self.settings.tunnel_local_port, remote_port=self.settings.remote_llama_swap_port,
        )
        if not self.settings.dry_run:
            await self._wait_for_upstream_health()

    async def ensure_ready(
        self, profile_slug: Optional[str] = None, gpu_override: Optional[str] = None,
    ) -> ModelProfile:
        profile = self.repo.get_profile(profile_slug) if profile_slug else self.repo.get_default_profile()
        if profile is None or not profile.enabled:
            raise ValueError(f"Perfil de modelo '{profile_slug}' não encontrado ou desabilitado.")
        async with self._lifecycle_lock:
            if self._closing:
                raise ColabDriverError("O gerenciador está encerrando.")
            gpu_matches = not gpu_override or gpu_override.upper() == self.state.active_gpu
            if self.can_serve(profile.slug) and gpu_matches:
                self.mark_activity()
                return profile
            if (self.state.status == RuntimeStatus.READY and gpu_matches
                    and self.state.active_profile_slug == profile.slug):
                self.state.status = RuntimeStatus.BOOTSTRAPPING
                try:
                    await self._connect_tunnel(self.state.session_name)
                except (Exception, asyncio.CancelledError) as exc:
                    await self._recover_failed_start(exc)
                    raise
                self.state.status = RuntimeStatus.READY
                self.mark_activity()
                return profile

            try:
                await self._check_allocation_budget()
            except BudgetCapExceededError:
                if self.state.status in {RuntimeStatus.SLEEPING, RuntimeStatus.ERROR}:
                    self.release_session_lock()
                raise
            if self.state.status == RuntimeStatus.DRAINING or self.repo.get_managed_runtime(self.settings.dry_run):
                await self._release_owned("preparação do próximo runtime")
                await self._check_allocation_budget()
            name = self.settings.colab_session_name
            self.state.session_name = name
            self.state.last_error = None
            candidates = [gpu_override.upper()] if gpu_override else [profile.preferred_gpu.upper()]
            if not gpu_override and profile.fallback_gpu and profile.fallback_gpu.upper() not in candidates:
                candidates.append(profile.fallback_gpu.upper())
            try:
                gpu = await self._allocate(name, candidates)
                self.state.status = RuntimeStatus.BOOTSTRAPPING
                self.state.active_gpu = gpu
                cfg = self.repo.get_config()
                swap_config = build_llama_swap_yaml([profile], idle_unload_seconds=0)
                await self.driver.upload_text_file(name, "/content/llama-swap.yaml", swap_config)
                script = build_worker_bootstrap_script(
                    profile, self.settings.remote_llama_swap_port, cfg.max_nvme_models_gb,
                )
                output = await self.driver.exec_python(name, script, timeout=600)
                if not self.settings.dry_run and WORKER_STARTED not in output.splitlines():
                    diagnostic = next(
                        (line.removeprefix(WORKER_ERROR).strip() for line in output.splitlines()
                         if line.startswith(WORKER_ERROR)),
                        None,
                    )
                    raise ColabDriverError(diagnostic or "O kernel não confirmou o início do worker.")
                await self._connect_tunnel(name)
                if not self.settings.dry_run:
                    await self._warm_model(profile.slug)
                self.state.status = RuntimeStatus.READY
                self.state.active_profile_slug = profile.slug
                self.state.started_at = utc_now_iso()
                self.mark_activity()
                self.repo.add_event("INFO", "orchestrator", f"Modelo '{profile.slug}' pronto na GPU {gpu}.")
                return profile
            except (Exception, asyncio.CancelledError) as exc:
                await self._recover_failed_start(exc)
                raise

    async def _allocate(self, name: str, candidates: list[str]) -> str:
        last_error = None
        for gpu in candidates:
            before = await self.driver.list_assignments()
            if self._named_assignment(before, name):
                raise ColabDriverError(f"Já existe um runtime ativo com o nome {name!r}.")
            tracked = ManagedRuntime(name, previous_endpoints=tuple(entry.endpoint for entry in before),
                                     settle_until=time.time() + 240)
            self.repo.save_managed_runtime(self.settings.dry_run, tracked)
            self.state.status = RuntimeStatus.PROVISIONING
            self.repo.add_event("INFO", "colab", f"Provisionando '{name}' com GPU {gpu}.")
            try:
                await self.driver.create_runtime(name, gpu=gpu)
            except ColabAllocationRejected as exc:
                self.repo.save_managed_runtime(self.settings.dry_run, replace(tracked, settle_until=0))
                await self._release_owned("alocação recusada")
                last_error = exc
                if gpu != candidates[-1]:
                    await self._check_allocation_budget()
                continue
            current = self._named_assignment(await self.driver.list_assignments(), name)
            if current is None or current.endpoint in tracked.previous_endpoints:
                raise ColabDriverError("O CLI não confirmou a identidade do novo runtime.")
            self.repo.save_managed_runtime(self.settings.dry_run, replace(tracked, endpoint=current.endpoint))
            return gpu
        raise last_error or ColabDriverError("Nenhuma GPU disponível.")

    async def _recover_failed_start(self, error: BaseException) -> None:
        self.release_session_lock()
        try:
            await self._release_owned("falha de preparação")
        except Exception as cleanup_error:
            self.repo.add_event("WARNING", "orchestrator", f"Liberação pendente: {cleanup_error}")
        else:
            if not isinstance(error, asyncio.CancelledError):
                self.state.status = RuntimeStatus.ERROR
                self.state.last_error = str(error)
        if not isinstance(error, asyncio.CancelledError):
            self.repo.add_event("ERROR", "bootstrap", str(error))

    async def _wait_for_upstream_health(self, timeout: float = 45) -> None:
        deadline = time.monotonic() + timeout
        diagnostic = "Sem resposta do worker."
        async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
            while time.monotonic() < deadline:
                if error := await self.driver.tunnel_exit_error():
                    raise ColabDriverError(error)
                try:
                    response = await client.get(f"{self.upstream_base_url}/health")
                    if response.status_code == 200:
                        return
                    diagnostic = f"HTTP {response.status_code}."
                except httpx.HTTPError as exc:
                    diagnostic = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(min(1.5, max(0, deadline - time.monotonic())))
        raise ColabDriverError(f"O healthcheck do worker não confirmou disponibilidade. {diagnostic}")

    async def _warm_model(self, slug: str) -> None:
        timeout = httpx.Timeout(float(self.settings.blocking_wake_timeout_seconds), connect=5.0)
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            response = await client.post(
                f"{self.upstream_base_url}/v1/chat/completions",
                json={"model": slug, "messages": [{"role": "user", "content": "Reply with OK."}],
                      "max_tokens": 16, "stream": False, "temperature": 0,
                      "chat_template_kwargs": {"enable_thinking": False}},
            )
            response.raise_for_status()
            choices = response.json().get("choices") or []
            content = choices[0].get("message", {}).get("content") if choices else None
            if not isinstance(content, str) or not content.strip():
                raise ColabDriverError("O modelo não devolveu conteúdo no aquecimento.")

    async def _release_owned(self, reason: str) -> None:
        simulated = self.settings.dry_run
        runtime = self.repo.get_managed_runtime(simulated)
        if runtime is None and self.state.status == RuntimeStatus.DRAINING:
            # Adopt the configured alias for deployments upgraded from v0.1.
            legacy = self._named_assignment(await self.driver.list_assignments(), self.settings.colab_session_name)
            if legacy:
                runtime = ManagedRuntime(legacy.name, legacy.endpoint)
                self.repo.save_managed_runtime(simulated, runtime)
        if runtime is None:
            await self.driver.stop_ssh_tunnel()
            self.state.status = RuntimeStatus.SLEEPING
            self.state.last_error = None
            return

        self.state.status = RuntimeStatus.DRAINING
        self.state.session_name = runtime.session_name
        try:
            drain_deadline = time.monotonic() + 15.0
            while self.state.in_flight_requests > 0 and time.monotonic() < drain_deadline:
                await asyncio.sleep(0.5)
            assignments = await self.driver.list_assignments()
            named = self._named_assignment(assignments, runtime.session_name)
            stop_error = None
            if named is not None:
                if ((runtime.endpoint is not None and runtime.endpoint != named.endpoint)
                        or named.endpoint in runtime.previous_endpoints):
                    raise ColabDriverError("A identidade do runtime mudou. Nenhuma sessão foi encerrada.")
                if runtime.endpoint is None:
                    runtime = replace(runtime, endpoint=named.endpoint)
                    self.repo.save_managed_runtime(simulated, runtime)
                try:
                    await self.driver.stop_runtime(runtime.session_name)
                except (ColabDriverError, OSError) as exc:
                    stop_error = exc
                assignments = await self.driver.list_assignments()
            else:
                await self.driver.stop_ssh_tunnel()
            if any(entry.endpoint == runtime.endpoint or entry.name == runtime.session_name for entry in assignments):
                raise ColabDriverError("Liberação do runtime ainda não confirmada.") from stop_error
            if runtime.endpoint is None and (
                time.time() < runtime.settle_until
                or any(entry.name == "?" and entry.endpoint not in runtime.previous_endpoints for entry in assignments)
            ):
                raise ColabDriverError("Alocação anterior ainda sem identificação confirmada.")
            self.repo.clear_managed_runtime(simulated)
        except Exception as exc:
            self.state.last_error = str(exc)
            raise
        self.state.status = RuntimeStatus.SLEEPING
        self.state.active_profile_slug = None
        self.state.active_gpu = None
        self.state.started_at = None
        self.state.last_error = None
        self.repo.add_event("INFO", "orchestrator", f"Liberação do runtime confirmada ({reason}).")

    async def stop_runtime(
        self, reason: str = "manual", *, retry_only: bool = False, expected_start: Optional[str] = None,
    ) -> None:
        if not retry_only and expected_start is None:
            await self._cancel_background_wake()
        async with self._lifecycle_lock:
            if retry_only and self.state.status != RuntimeStatus.DRAINING:
                return
            if expected_start is not None and (self.state.started_at != expected_start
                                                or self.state.status != RuntimeStatus.READY):
                return
            await self._release_owned(reason)
            self.release_session_lock()

    async def _cancel_background_wake(self) -> None:
        task = self._wake_task
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def shutdown(self) -> None:
        self._closing = True
        try:
            await self.stop_runtime("desligamento do serviço")
        except Exception as exc:
            self.repo.add_event("ERROR", "orchestrator", f"Liberação pendente após desligamento: {exc}")
        finally:
            await self.driver.stop_ssh_tunnel()
