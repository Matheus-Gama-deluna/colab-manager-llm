"""OpenAI-compatible inference gateway (/v1/*) for Hermes Agent and OmniRouter."""

from __future__ import annotations

import json
import time
from contextlib import AsyncExitStack
from typing import Any, Optional
from uuid import uuid4

import anyio
import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from colab_orchestrator.orchestrator import (
    BudgetCapExceededError,
    Orchestrator,
    RuntimeStatus,
    SessionLockConflictError,
)
from colab_orchestrator.security import require_inference_auth

router = APIRouter(prefix="/v1", tags=["openai"], dependencies=[Depends(require_inference_auth)])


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
    *,
    body: Optional[dict[str, Any]] = None,
    require_ready: bool = False,
) -> Any:
    orch: Orchestrator = request.app.state.orchestrator
    repo = request.app.state.repo
    cfg = repo.get_config()

    if body is None:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="O corpo precisa ser um objeto JSON.")
    requested_model = body.get("model")
    if requested_model is not None and not isinstance(requested_model, str):
        raise HTTPException(status_code=400, detail="model precisa ser uma string.")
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

    if require_ready and not orch.can_serve(profile.slug):
        raise HTTPException(503, "O runtime do perfil ainda não está pronto.", headers={"Retry-After": "3"})

    session_id = x_session_id or x_opencode_session
    try:
        orch.acquire_or_validate_session_lock(session_id)
    except SessionLockConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    policy = x_cold_start_policy or cfg.cold_start_policy
    is_ready = orch.can_serve(profile.slug)

    if not is_ready:
        if policy == "fail_fast_warmup":
            try:
                if orch.state.status != RuntimeStatus.READY:
                    orch.check_known_budget()
            except BudgetCapExceededError as exc:
                if orch.state.status in {RuntimeStatus.SLEEPING, RuntimeStatus.ERROR}:
                    orch.release_session_lock()
                raise HTTPException(status_code=429, detail=str(exc)) from exc

            orch.trigger_background_wake(profile_slug=profile.slug)
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "90"},
                content={
                    "error": {
                        "message": (
                            f"Colab GPU está em {orch.state.status.value}; disponibilidade pendente "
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

    orch.mark_activity()

    # DRY_RUN mock response for safe end-to-end Hermes/OmniRouter verification without CU spend
    if orch.settings.dry_run:
        if upstream_path == "/v1/chat/completions" and body.get("stream"):
            return _simulate_chat_stream(body, profile.slug, simulate_search=require_ready)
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

    upstream_url = f"{orch.upstream_base_url}{upstream_path}"
    timeout = httpx.Timeout(300.0, connect=15.0)
    stack = AsyncExitStack()
    closed = False
    streaming = False
    orch.state.in_flight_requests += 1

    async def finish() -> None:
        nonlocal closed
        if closed:
            return
        closed = True
        try:
            with anyio.CancelScope(shield=True):
                await stack.aclose()
        finally:
            orch.state.in_flight_requests -= 1
            orch.mark_activity()

    try:
        client = await stack.enter_async_context(httpx.AsyncClient(timeout=timeout, trust_env=False))
        response = await stack.enter_async_context(client.stream("POST", upstream_url, json=body))
        headers = {}
        if retry_after := response.headers.get("Retry-After"):
            headers["Retry-After"] = retry_after
        if not body.get("stream", False) or response.status_code >= 400:
            await response.aread()
            try:
                content = response.json()
            except ValueError:
                if response.status_code < 400:
                    raise HTTPException(status_code=502, detail="Resposta inválida do servidor de inferência.")
                content = {"error": {"message": "O servidor de inferência devolveu um erro."}}
            return JSONResponse(status_code=response.status_code, content=content, headers=headers)
        if response.headers.get("content-type", "").split(";", 1)[0] != "text/event-stream":
            raise HTTPException(status_code=502, detail="O servidor de inferência não abriu um stream SSE.")

        async def stream_generator():
            try:
                async for chunk in response.aiter_bytes():
                    orch.mark_activity()
                    yield chunk
            finally:
                await finish()

        outgoing = StreamingResponse(
            stream_generator(), status_code=response.status_code, media_type="text/event-stream",
            headers=headers, background=BackgroundTask(finish),
        )
        streaming = True
        return outgoing
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Falha de comunicação com o servidor de inferência.") from exc
    finally:
        if not streaming:
            await finish()



def _simulate_chat_stream(
    body: dict[str, Any], slug: str, *, simulate_search: bool,
) -> StreamingResponse:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict):
        raise HTTPException(400, "messages precisa conter pelo menos uma mensagem.")
    last = messages[-1]
    text = last.get("content")
    if (
        simulate_search and body.get("tools") and body.get("tool_choice") == "auto"
        and isinstance(text, str)
        and any(word in text.lower() for word in ("busca", "pesquis", "hoje", "atual"))
    ):
        query = json.dumps({"query": text[:300]}, ensure_ascii=False)
        midpoint = len(query) // 2
        deltas = [
            {"tool_calls": [{"index": 0, "id": "sim-search", "type": "function",
                             "function": {"name": "web_search", "arguments": query[:midpoint]}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": query[midpoint:]}}]},
        ]
        finish_reason = "tool_calls"
    else:
        if simulate_search and last.get("role") == "tool":
            answer = "[DRY_RUN] A busca simulada devolveu a fonte [1]."
        elif len(messages) > 1:
            answer = "[DRY_RUN] Resposta simulada com o histórico da conversa."
        else:
            answer = f"[DRY_RUN] Resposta simulada do perfil '{slug}'."
        midpoint = len(answer) // 2
        deltas = [{"content": answer[:midpoint]}, {"content": answer[midpoint:]}]
        finish_reason = "stop"

    metadata = {
        "id": f"chatcmpl-dryrun-{uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": slug,
    }

    async def events():
        for delta, reason in [
            ({"role": "assistant"}, None),
            *((item, None) for item in deltas),
            ({}, finish_reason),
        ]:
            chunk = {**metadata, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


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
