"""Core runtime orchestrator: state machine, GPU fallback, Session Lock, and wake policies."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

import httpx

from colab_orchestrator.bootstrap_builder import (
    build_llama_swap_yaml,
    build_worker_bootstrap_script,
)
from colab_orchestrator.colab_driver import ColabDriver, ColabDriverError, UsageSnapshot
from colab_orchestrator.config import Settings
from colab_orchestrator.db import ModelProfile, Repository, utc_now_iso
from colab_orchestrator.security import SecretVault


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
        vault: SecretVault,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.driver = driver
        self.vault = vault
        self.state = RuntimeSnapshot(session_name=settings.colab_session_name)
        self._lifecycle_lock = asyncio.Lock()
        self._wake_task: Optional[asyncio.Task[None]] = None
        self._ready_event = asyncio.Event()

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
        """Detect and clean up orphaned Colab sessions left from a prior crash/restart."""
        try:
            sessions = await self.driver.list_sessions()
            if self.settings.colab_session_name in sessions:
                self.repo.add_event(
                    "WARNING",
                    "orchestrator",
                    f"Sessão órfã '{self.settings.colab_session_name}' detectada no startup; encerrando para evitar consumo de CUs.",
                )
                await self.driver.stop_runtime(self.settings.colab_session_name)
        except Exception as exc:
            self.repo.add_event(
                "WARNING",
                "orchestrator",
                f"Não foi possível reconciliar sessões no startup: {exc}",
            )
        await self.refresh_usage()

    async def refresh_usage(self) -> Optional[UsageSnapshot]:
        try:
            snap = await self.driver.get_usage()
            self.state.usage_balance_cu = snap.balance_cu
            self.state.usage_burn_rate = snap.burn_rate_cu_per_hour
            self.state.usage_updated_at = utc_now_iso()
            return snap
        except Exception as exc:
            self.repo.add_event("WARNING", "budget", f"Falha ao consultar colab usage: {exc}")
            return None

    def _check_budget_cap(self) -> None:
        cfg = self.repo.get_config()
        if (
            self.state.usage_balance_cu is not None
            and self.state.usage_balance_cu < cfg.cu_hard_cap_min_balance
        ):
            raise BudgetCapExceededError(
                f"Saldo de Compute Units ({self.state.usage_balance_cu:.1f} CU) abaixo do Hard Cap configurado ({cfg.cu_hard_cap_min_balance:.1f} CU)."
            )

    def acquire_or_validate_session_lock(
        self,
        requested_model: str,
        session_id: Optional[str],
    ) -> None:
        """Prevent secondary clients from triggering a model swap and wiping active KV cache."""
        cfg = self.repo.get_config()
        if cfg.session_lock_ttl_minutes <= 0:
            return
        now = time.time()
        lock_active = (
            self.state.locked_until_ts > now
            and self.state.active_profile_slug is not None
            and self.state.status == RuntimeStatus.READY
        )
        if lock_active and requested_model != self.state.active_profile_slug:
            if not session_id or session_id != self.state.locked_session_id:
                raise SessionLockConflictError(
                    f"GPU travada no modelo '{self.state.active_profile_slug}' pela sessão ativa "
                    f"(restam {int(self.state.locked_until_ts - now)}s). Evitando limpeza do KV cache."
                )

        if session_id:
            self.state.locked_session_id = session_id
            self.state.locked_until_ts = now + (cfg.session_lock_ttl_minutes * 60)

    def release_session_lock(self) -> None:
        self.state.locked_session_id = None
        self.state.locked_until_ts = 0.0

    def mark_activity(self) -> None:
        self.state.last_activity_ts = time.time()

    def trigger_background_wake(
        self,
        profile_slug: Optional[str] = None,
        gpu_override: Optional[str] = None,
    ) -> None:
        """Start provisioning in background if sleeping/errored (non-blocking)."""
        if self.state.status in {
            RuntimeStatus.PROVISIONING,
            RuntimeStatus.BOOTSTRAPPING,
            RuntimeStatus.READY,
        }:
            return
        if self._wake_task and not self._wake_task.done():
            return
        self._wake_task = asyncio.create_task(
            self.ensure_ready(profile_slug=profile_slug, gpu_override=gpu_override)
        )

    async def ensure_ready(
        self,
        profile_slug: Optional[str] = None,
        gpu_override: Optional[str] = None,
    ) -> ModelProfile:
        """Provision and bootstrap a Colab runtime for the target profile."""
        profile = (
            self.repo.get_profile(profile_slug)
            if profile_slug
            else self.repo.get_default_profile()
        )
        if profile is None or not profile.enabled:
            raise ValueError(f"Perfil de modelo '{profile_slug}' não encontrado ou desabilitado.")

        # Fast path: already ready and tunnel healthy
        if self.state.status == RuntimeStatus.READY and self.driver.is_tunnel_alive():
            if self.state.active_profile_slug == profile.slug and not gpu_override:
                self.mark_activity()
                return profile
            # Same GPU can hot-swap inside llama-swap without recreating the Colab VM
            if not gpu_override or gpu_override.upper() == self.state.active_gpu:
                self.state.active_profile_slug = profile.slug
                self.mark_activity()
                self.repo.add_event(
                    "INFO",
                    "orchestrator",
                    f"Hot-swap delegado ao llama-swap para '{profile.slug}' na GPU {self.state.active_gpu}.",
                )
                return profile

        async with self._lifecycle_lock:
            # Re-check after acquiring lock
            if (
                self.state.status == RuntimeStatus.READY
                and self.driver.is_tunnel_alive()
                and (not gpu_override or gpu_override.upper() == self.state.active_gpu)
            ):
                self.state.active_profile_slug = profile.slug
                self.mark_activity()
                return profile

            self._check_budget_cap()
            self._ready_event.clear()
            self.state.last_error = None

            if self.state.status != RuntimeStatus.SLEEPING:
                await self.driver.stop_runtime(self.state.session_name)

            gpu_candidates: list[str] = []
            if gpu_override:
                gpu_candidates.append(gpu_override.upper())
            else:
                gpu_candidates.append(profile.preferred_gpu.upper())
                if profile.fallback_gpu and profile.fallback_gpu.upper() not in gpu_candidates:
                    gpu_candidates.append(profile.fallback_gpu.upper())

            self.state.status = RuntimeStatus.PROVISIONING
            chosen_gpu: Optional[str] = None
            last_exc: Optional[Exception] = None

            for gpu in gpu_candidates:
                try:
                    self.repo.add_event(
                        "INFO",
                        "colab",
                        f"Provisionando runtime '{self.state.session_name}' com GPU {gpu} para '{profile.slug}'...",
                    )
                    await self.driver.create_runtime(self.state.session_name, gpu=gpu)
                    chosen_gpu = gpu
                    break
                except ColabDriverError as exc:
                    last_exc = exc
                    self.repo.add_event(
                        "WARNING",
                        "colab",
                        f"GPU {gpu} indisponível ({exc}). Tentando fallback...",
                    )

            if chosen_gpu is None:
                self.state.status = RuntimeStatus.ERROR
                self.state.last_error = str(last_exc or "Nenhuma GPU disponível.")
                raise ColabDriverError(self.state.last_error)

            try:
                self.state.status = RuntimeStatus.BOOTSTRAPPING
                self.state.active_gpu = chosen_gpu
                cfg = self.repo.get_config()
                hf_token = (
                    self.vault.decrypt(cfg.hf_token_encrypted)
                    if cfg.hf_token_encrypted
                    else self.settings.initial_hf_token
                )

                all_profiles = self.repo.list_profiles(enabled_only=True)
                swap_yaml = build_llama_swap_yaml(
                    all_profiles,
                    idle_unload_seconds=cfg.idle_ttl_seconds_for_gpu(chosen_gpu),
                )
                await self.driver.upload_text_file(
                    self.state.session_name,
                    "/content/llama-swap.yaml",
                    swap_yaml,
                )

                bootstrap_py = build_worker_bootstrap_script(
                    target_profile=profile,
                    remote_port=self.settings.remote_llama_swap_port,
                    max_nvme_gb=cfg.max_nvme_models_gb,
                    hf_token=hf_token,
                )
                self.repo.add_event(
                    "INFO",
                    "bootstrap",
                    f"Hidratando '{profile.slug}' via Hugging Face (hf_xet) e iniciando llama-swap...",
                )
                await self.driver.exec_python(
                    self.state.session_name,
                    bootstrap_py,
                    timeout=600,
                )

                await self.driver.start_ssh_tunnel(
                    self.state.session_name,
                    local_port=self.settings.tunnel_local_port,
                    remote_port=self.settings.remote_llama_swap_port,
                )

                if not self.settings.dry_run:
                    await self._wait_for_upstream_health(timeout=45)

                self.state.status = RuntimeStatus.READY
                self.state.active_profile_slug = profile.slug
                self.state.started_at = utc_now_iso()
                self.mark_activity()
                self._ready_event.set()
                self.repo.add_event(
                    "INFO",
                    "orchestrator",
                    f"Runtime READY na GPU {chosen_gpu} servindo '{profile.slug}' em {self.upstream_base_url}.",
                )
                return profile
            except Exception as exc:
                self.state.status = RuntimeStatus.ERROR
                self.state.last_error = str(exc)
                self.repo.add_event(
                    "ERROR",
                    "bootstrap",
                    f"Erro durante bootstrap ({exc}). Encerrando runtime para proteger CUs.",
                )
                try:
                    await self.driver.stop_runtime(self.state.session_name)
                except Exception:
                    pass
                raise

    async def _wait_for_upstream_health(self, timeout: int = 45) -> None:
        deadline = time.time() + timeout
        async with httpx.AsyncClient(timeout=5.0) as client:
            while time.time() < deadline:
                try:
                    resp = await client.get(f"{self.upstream_base_url}/running")
                    if resp.status_code < 500:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(1.5)
        raise ColabDriverError(
            f"llama-swap não respondeu no túnel local {self.upstream_base_url} em {timeout}s."
        )

    async def stop_runtime(self, reason: str = "manual") -> None:
        async with self._lifecycle_lock:
            if self.state.status == RuntimeStatus.SLEEPING:
                return
            self.state.status = RuntimeStatus.DRAINING
            self.repo.add_event(
                "INFO",
                "orchestrator",
                f"Encerrando runtime ({reason})...",
            )
            # Brief drain window for in-flight requests
            drain_deadline = time.time() + 15.0
            while self.state.in_flight_requests > 0 and time.time() < drain_deadline:
                await asyncio.sleep(0.5)

            await self.driver.stop_runtime(self.state.session_name)
            self.state.status = RuntimeStatus.SLEEPING
            self.state.active_profile_slug = None
            self.state.active_gpu = None
            self.state.started_at = None
            self.release_session_lock()
            self._ready_event.clear()
            self.repo.add_event("INFO", "orchestrator", f"Runtime desligado ({reason}). Custo = 0 CU.")
