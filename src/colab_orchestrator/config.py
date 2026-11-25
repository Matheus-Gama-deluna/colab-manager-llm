"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8090
    master_api_key: str = "sk-colab-dev-change-me"
    vault_master_key: str = ""
    data_dir: Path = Path("./data")
    database_path: Path = Path("./data/orchestrator.db")
    colab_cli_bin: str = "colab"
    colab_session_name: str = "colab-llm-worker"
    tunnel_local_port: int = 8081
    remote_llama_swap_port: int = 8081
    initial_hf_token: str = ""
    dry_run: bool = False
    watchdog_interval_seconds: int = 30
    usage_poll_interval_seconds: int = 120
    blocking_wake_timeout_seconds: int = 240

    @classmethod
    def from_env(cls) -> Settings:
        data_dir = Path(os.getenv("DATA_DIR", "./data")).resolve()
        db_path_env = os.getenv("DATABASE_PATH")
        database_path = (
            Path(db_path_env).resolve() if db_path_env else data_dir / "orchestrator.db"
        )
        return cls(
            host=os.getenv("ORCHESTRATOR_HOST", "127.0.0.1"),
            port=int(os.getenv("ORCHESTRATOR_PORT", "8090")),
            master_api_key=os.getenv("MASTER_API_KEY", "sk-colab-dev-change-me"),
            vault_master_key=os.getenv("VAULT_MASTER_KEY", ""),
            data_dir=data_dir,
            database_path=database_path,
            colab_cli_bin=os.getenv("COLAB_CLI_BIN", "colab"),
            colab_session_name=os.getenv("COLAB_SESSION_NAME", "colab-llm-worker"),
            tunnel_local_port=int(os.getenv("TUNNEL_LOCAL_PORT", "8081")),
            remote_llama_swap_port=int(os.getenv("REMOTE_LLAMA_SWAP_PORT", "8081")),
            initial_hf_token=os.getenv("HF_TOKEN", ""),
            dry_run=_parse_bool(os.getenv("DRY_RUN"), default=False),
            watchdog_interval_seconds=int(os.getenv("WATCHDOG_INTERVAL_SECONDS", "30")),
            usage_poll_interval_seconds=int(os.getenv("USAGE_POLL_INTERVAL_SECONDS", "120")),
            blocking_wake_timeout_seconds=int(
                os.getenv("BLOCKING_WAKE_TIMEOUT_SECONDS", "240")
            ),
        )
