"""Lightweight Jinja2 Web Panel routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(tags=["web"])


@router.get("/", response_class=HTMLResponse)
async def dashboard(request: Request) -> HTMLResponse:
    orch = request.app.state.orchestrator
    repo = request.app.state.repo
    settings = request.app.state.settings
    profiles = repo.list_profiles()
    default_profile = repo.get_default_profile()
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "status": orch.get_status_dict(),
            "profiles": [p.to_dict() for p in profiles],
            "config": repo.get_config().to_public_dict(),
            "events": repo.list_events(limit=30),
            "base_url": f"http://127.0.0.1:{settings.port}/v1",
            "default_model": default_profile.slug if default_profile else "qwen3.8-27b-abliterated",
            "llama_swap_ui": f"http://127.0.0.1:{settings.tunnel_local_port}/ui",
        },
    )
