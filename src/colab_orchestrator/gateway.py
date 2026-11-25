"""OpenAI-compatible inference gateway (/v1/*) for Hermes Agent and OmniRouter."""

from __future__ import annotations

import json
import time
from typing import Any, Optional

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from colab_orchestrator.orchestrator import (
    BudgetCapExceededError,
    Orchestrator,
    RuntimeStatus,
    SessionLockConflictError,
)
from colab_orchestrator.security import require_bearer_auth

router = APIRouter(prefix="/v1", tags=["openai"], dependencies=[Depends(require_bearer_auth)])


@router.get("/models")
async def list_models(request: Request) -> dict[str, Any]:
    """Always exposes enabled catalog profiles so OmniRouter and Hermes see a stable model list."""
    repo = request.app.state.repo
    orch: Orchestrator = request.app.state.orchestrator
    profiles = repo.list_profiles(enabled_only=True)
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": p.slug,
                "object": "model",
                "created": now,
                "owned_by": "colab-orchestrator",
                "context_length": p.context_length,
                "metadata": {
                    "display_name": p.display_name,
                    "hf_repo": p.hf_repo,
                    "preferred_gpu": p.preferred_gpu,
                    "active": (
                        orch.state.status == RuntimeStatus.READY
                        and orch.state.active_profile_slug == p.slug
                    ),
                },
            }
            for p in profiles
        ],
    }


async def _proxy_openai_request(
    request: Request,
    upstream_path: str,
    x_session_id: Optional[str] = None,
    x_opencode_session: Optional[str] = None,
    x_cold_start_policy: Optional[str] = None,
) -> Any:
    orch: Orchestrator = request.app.state.orchestrator
    repo = request.app.state.repo
    cfg = repo.get_config()

    try:
        body: dict[str, Any] = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

    requested_model = body.get("model")
    if not requested_model:
        default_profile = repo.get_default_profile()
        if not default_profile:
            raise HTTPException(status_code=404, detail="Nenhum perfil de modelo habilitado.")
        requested_model = default_profile.slug
        body["model"] = requested_model

    profile = repo.get_profile(requested_model)
    if not profile or not profile.enabled:
        raise HTTPException(
            status_code=404,
            detail=f"Modelo '{requested_model}' não cadastrado ou desabilitado no catálogo.",
        )

    session_id = x_session_id or x_opencode_session
    try:
        orch.acquire_or_validate_session_lock(requested_model, session_id)
    except SessionLockConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    policy = x_cold_start_policy or cfg.cold_start_policy
    is_ready = orch.state.status == RuntimeStatus.READY and orch.driver.is_tunnel_alive()

    if not is_ready:
        if policy == "fail_fast_warmup":
            try:
                orch._check_budget_cap()
            except BudgetCapExceededError as exc:
                raise HTTPException(status_code=429, detail=str(exc)) from exc

            orch.trigger_background_wake(profile_slug=profile.slug)
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "90"},
                content={
                    "error": {
                        "message": (
                            f"Colab GPU está em {orch.state.status.value}; warm-up iniciado em background "
                            f"para '{profile.slug}'. Use o fallback neste turno."
                        ),
                        "type": "service_unavailable",
                        "code": "colab_warming_up",
                    }
                },
            )
        else:
            try:
                await orch.ensure_ready(profile_slug=profile.slug)
            except BudgetCapExceededError as exc:
                raise HTTPException(status_code=429, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"Falha ao acordar Colab: {exc}") from exc

    # Inject profile extra_body if defined and not explicitly overridden
    try:
        extra_body = json.loads(profile.extra_body_json or "{}")
        if isinstance(extra_body, dict):
            for key, value in extra_body.items():
                body.setdefault(key, value)
    except json.JSONDecodeError:
        pass

    orch.state.active_profile_slug = profile.slug
    orch.mark_activity()

    # DRY_RUN mock response for safe end-to-end Hermes/OmniRouter verification without CU spend
    if orch.settings.dry_run:
        return {
            "id": f"chatcmpl-dryrun-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": profile.slug,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": (
                            f"[DRY_RUN] Resposta simulada do perfil '{profile.slug}' "
                            f"(GPU {orch.state.active_gpu}, contexto {profile.context_length})."
                        ),
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 24, "total_tokens": 36},
        }

    is_stream = bool(body.get("stream", False))
    upstream_url = f"{orch.upstream_base_url}{upstream_path}"
    orch.state.in_flight_requests += 1

    if is_stream:
        async def stream_generator():
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
                    async with client.stream("POST", upstream_url, json=body) as resp:
                        if resp.status_code >= 400:
                            err_text = await resp.aread()
                            yield f"data: {json.dumps({'error': err_text.decode('utf-8', errors='replace')})}\n\n"
                            return
                        async for chunk in resp.aiter_bytes():
                            orch.mark_activity()
                            yield chunk
            finally:
                orch.state.in_flight_requests = max(0, orch.state.in_flight_requests - 1)
                orch.mark_activity()

        return StreamingResponse(stream_generator(), media_type="text/event-stream")

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
            resp = await client.post(upstream_url, json=body)
            return JSONResponse(status_code=resp.status_code, content=resp.json())
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Erro ao comunicar com llama-swap no túnel local: {exc}",
        ) from exc
    finally:
        orch.state.in_flight_requests = max(0, orch.state.in_flight_requests - 1)
        orch.mark_activity()


@router.post("/chat/completions")
async def chat_completions(
    request: Request,
    x_session_id: Optional[str] = Header(default=None),
    x_opencode_session: Optional[str] = Header(default=None),
    x_cold_start_policy: Optional[str] = Header(default=None),
) -> Any:
    return await _proxy_openai_request(
        request,
        upstream_path="/v1/chat/completions",
        x_session_id=x_session_id,
        x_opencode_session=x_opencode_session,
        x_cold_start_policy=x_cold_start_policy,
    )


@router.post("/responses")
async def responses_endpoint(
    request: Request,
    x_session_id: Optional[str] = Header(default=None),
    x_opencode_session: Optional[str] = Header(default=None),
    x_cold_start_policy: Optional[str] = Header(default=None),
) -> Any:
    return await _proxy_openai_request(
        request,
        upstream_path="/v1/responses",
        x_session_id=x_session_id,
        x_opencode_session=x_opencode_session,
        x_cold_start_policy=x_cold_start_policy,
    )


@router.post("/embeddings")
async def embeddings_endpoint(
    request: Request,
    x_session_id: Optional[str] = Header(default=None),
    x_cold_start_policy: Optional[str] = Header(default=None),
) -> Any:
    return await _proxy_openai_request(
        request,
        upstream_path="/v1/embeddings",
        x_session_id=x_session_id,
        x_cold_start_policy=x_cold_start_policy,
    )
