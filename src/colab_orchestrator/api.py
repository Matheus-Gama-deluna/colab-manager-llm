"""Management REST API (/api/*) for UI, CLI scripts, and Hermes Agent control."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from colab_orchestrator.catalog import catalog_profile
from colab_orchestrator.colab_driver import ColabDriverError
from colab_orchestrator.db import ModelProfile
from colab_orchestrator.orchestrator import BudgetCapExceededError, Orchestrator
from colab_orchestrator.schemas import (
    ProfileUpsertRequest,
    RuntimeWakeRequest,
    SettingsUpdateRequest,
)
from colab_orchestrator.security import require_bearer_auth
from colab_orchestrator.web_search import search_fingerprint, supports_search

router = APIRouter(prefix="/api", tags=["control"], dependencies=[Depends(require_bearer_auth)])


@router.get("/status")
async def get_status(request: Request) -> dict[str, Any]:
    orch: Orchestrator = request.app.state.orchestrator
    return orch.get_status_dict()


@router.post("/runtime/up")
async def wake_runtime(payload: RuntimeWakeRequest, request: Request) -> dict[str, Any]:
    orch: Orchestrator = request.app.state.orchestrator
    try:
        profile = await orch.ensure_ready(
            profile_slug=payload.profile_slug,
            gpu_override=payload.gpu_override,
        )
    except BudgetCapExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"ok": True, "profile": profile.slug, "status": orch.get_status_dict()}


@router.post("/runtime/down")
async def stop_runtime(request: Request) -> dict[str, Any]:
    orch: Orchestrator = request.app.state.orchestrator
    try:
        await orch.stop_runtime(reason="api_request")
    except ColabDriverError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"ok": True, "status": orch.get_status_dict()}


@router.post("/runtime/unlock")
async def unlock_session(request: Request) -> dict[str, Any]:
    orch: Orchestrator = request.app.state.orchestrator
    orch.release_session_lock()
    return {"ok": True, "status": orch.get_status_dict()}


@router.post("/usage/refresh")
async def refresh_usage(request: Request) -> dict[str, Any]:
    orch: Orchestrator = request.app.state.orchestrator
    if await orch.refresh_usage() is None:
        raise HTTPException(status_code=503, detail="O saldo atual não pôde ser confirmado.")
    return {"ok": True, "usage": orch.get_status_dict()["usage"]}


@router.get("/profiles")
async def list_profiles(request: Request) -> list[dict[str, Any]]:
    repo = request.app.state.repo
    settings = request.app.state.settings
    return [
        {**catalog_profile(p, settings), "search_supported": supports_search(p, settings),
         "search_fingerprint": search_fingerprint(p),
         "search_provider_ready": bool(settings.brave_search_api_key) or settings.dry_run}
        for p in repo.list_profiles()
    ]


@router.post("/profiles")
async def upsert_profile(payload: ProfileUpsertRequest, request: Request) -> dict[str, Any]:
    repo = request.app.state.repo
    revision = payload.hf_revision
    existing = repo.get_profile(payload.slug)
    same_file = existing and (existing.hf_repo, existing.hf_filename) == (payload.hf_repo, payload.hf_filename)
    if same_file and "hf_revision" not in payload.model_fields_set:
        revision = existing.hf_revision
    same_artifact = same_file and existing.hf_revision == revision
    profile = ModelProfile(
        slug=payload.slug,
        display_name=payload.display_name,
        hf_repo=payload.hf_repo,
        hf_filename=payload.hf_filename,
        hf_revision=revision,
        engine=payload.engine,
        preferred_gpu=payload.preferred_gpu,
        fallback_gpu=payload.fallback_gpu,
        context_length=payload.context_length,
        parallel_slots=payload.parallel_slots,
        kv_cache_type=payload.kv_cache_type,
        enable_jinja=payload.enable_jinja,
        tool_call_parser=payload.tool_call_parser,
        extra_args=payload.extra_args,
        extra_body_json=payload.extra_body_json,
        is_default=payload.is_default,
        enabled=payload.enabled,
        notes=payload.notes,
        catalog_source=existing.catalog_source if same_artifact else "manual",
        file_size_bytes=existing.file_size_bytes if same_artifact else None,
    )
    saved = repo.upsert_profile(profile)
    repo.add_event("INFO", "catalog", f"Perfil '{saved.slug}' salvo ({saved.hf_repo}).")
    return saved.to_dict()


@router.delete("/profiles/{slug}")
async def delete_profile(slug: str, request: Request) -> dict[str, Any]:
    repo = request.app.state.repo
    deleted = repo.delete_profile(slug)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Perfil '{slug}' não encontrado.")
    repo.add_event("INFO", "catalog", f"Perfil '{slug}' removido.")
    return {"ok": True, "deleted": slug}


@router.get("/settings")
async def get_settings(request: Request) -> dict[str, Any]:
    return request.app.state.repo.get_config().to_public_dict()


@router.patch("/settings")
async def update_settings(payload: SettingsUpdateRequest, request: Request) -> dict[str, Any]:
    repo = request.app.state.repo
    vault = request.app.state.vault
    cfg = repo.get_config()

    if payload.cold_start_policy is not None:
        cfg.cold_start_policy = payload.cold_start_policy
    if payload.cu_hard_cap_min_balance is not None:
        cfg.cu_hard_cap_min_balance = payload.cu_hard_cap_min_balance
    if payload.idle_ttl_t4_minutes is not None:
        cfg.idle_ttl_t4_minutes = payload.idle_ttl_t4_minutes
    if payload.idle_ttl_l4_minutes is not None:
        cfg.idle_ttl_l4_minutes = payload.idle_ttl_l4_minutes
    if payload.idle_ttl_a100_minutes is not None:
        cfg.idle_ttl_a100_minutes = payload.idle_ttl_a100_minutes
    if payload.session_lock_ttl_minutes is not None:
        cfg.session_lock_ttl_minutes = payload.session_lock_ttl_minutes
    if payload.max_nvme_models_gb is not None:
        cfg.max_nvme_models_gb = payload.max_nvme_models_gb
    if payload.hf_token is not None:
        secret = payload.hf_token.strip()
        if secret and not request.app.state.settings.dry_run:
            raise HTTPException(status_code=422, detail="O worker está configurado para pesos públicos.")
        cfg.hf_token_encrypted = vault.encrypt(secret) if secret else ""

    saved = repo.update_config(cfg)
    repo.add_event("INFO", "settings", "Configurações de orçamento e política atualizadas.")
    return saved.to_public_dict()


@router.get("/logs")
async def get_logs(request: Request, limit: int = 50) -> list[dict[str, Any]]:
    return request.app.state.repo.list_events(limit=limit)


@router.get("/snippets")
async def get_integration_snippets(request: Request) -> dict[str, str]:
    settings = request.app.state.settings
    repo = request.app.state.repo
    default_profile = repo.get_default_profile()
    model_slug = default_profile.slug if default_profile else "qwen3.5-9b-l4-128k"
    base_url = f"http://127.0.0.1:{settings.port}/v1"

    hermes_yaml = f"""providers:
  colab:
    api: {base_url}
    key_env: COLAB_ORCHESTRATOR_KEY
    transport: chat_completions
    session_affinity_header: X-Session-Id
    default_model: {model_slug}
    context_length: {default_profile.context_length if default_profile else 65536}

model:
  provider: custom:colab
  default: {model_slug}

fallback_providers:
  - provider: openrouter
    model: anthropic/claude-sonnet-4"""

    omnirouter_json = f"""{{
  "provider": "openai-compatible",
  "name": "colab-ai-pro",
  "base_url": "{base_url}",
  "api_key": "<INFERENCE_API_KEY>",
  "default_model": "{model_slug}"
}}"""

    curl_cmd = (
        f"curl -s {base_url}/chat/completions \\\n"
        f'  -H "Authorization: Bearer $INFERENCE_API_KEY" \\\n'
        f'  -H "Content-Type: application/json" \\\n'
        f"  -d '{{\"model\": \"{model_slug}\", \"messages\": [{{\"role\": \"user\", \"content\": \"Olá!\"}}]}}'"
    )
    return {
        "hermes_yaml": hermes_yaml,
        "omnirouter_json": omnirouter_json,
        "curl": curl_cmd,
    }
