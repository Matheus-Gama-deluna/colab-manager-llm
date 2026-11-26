"""FastAPI application factory, lifecycle management, and CLI entrypoint."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from colab_orchestrator.api import router as api_router
from colab_orchestrator.budget_watchdog import BudgetWatchdog
from colab_orchestrator.catalog import router as catalog_router
from colab_orchestrator.colab_driver import ColabDriver
from colab_orchestrator.config import Settings
from colab_orchestrator.db import Repository
from colab_orchestrator.gateway import router as openai_router
from colab_orchestrator.orchestrator import Orchestrator
from colab_orchestrator.panel_chat import router as panel_chat_router
from colab_orchestrator.security import SecretVault
from colab_orchestrator.web import router as web_router


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    repo = Repository(cfg.database_path)
    vault = SecretVault(
        master_key=cfg.vault_master_key,
        fallback_key_file=cfg.data_dir / ".vault.key",
    )
    driver = ColabDriver(cfg)
    orchestrator = Orchestrator(settings=cfg, repo=repo, driver=driver)
    watchdog = BudgetWatchdog(orchestrator)

    app = FastAPI(
        title="Colab LLM Orchestrator",
        version="0.1.0",
        description="OpenAI-compatible gateway and runtime manager for Google Colab AI Pro.",
    )
    app.state.settings = cfg
    app.state.repo = repo
    app.state.vault = vault
    app.state.driver = driver
    app.state.orchestrator = orchestrator
    app.state.watchdog = watchdog

    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
    app.include_router(web_router)
    app.include_router(api_router)
    app.include_router(catalog_router)
    app.include_router(panel_chat_router)
    app.include_router(openai_router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "runtime": orchestrator.state.status.value}

    @app.on_event("startup")
    async def on_startup() -> None:
        await orchestrator.reconcile_on_startup()
        watchdog.start()

    @app.on_event("shutdown")
    async def on_shutdown() -> None:
        await watchdog.stop()
        await orchestrator.shutdown()

    return app


app = create_app()


def run_cli() -> None:
    import uvicorn

    cfg = Settings.from_env()
    uvicorn.run(
        "colab_orchestrator.main:app",
        host=cfg.host,
        port=cfg.port,
        reload=False,
    )
