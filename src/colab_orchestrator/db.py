"""SQLite persistence layer (WAL mode) with curated abliterated model presets."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


ALLOWED_GPUS = ("T4", "L4", "A100")
ALLOWED_ENGINES = ("llama-server", "vllm")
ALLOWED_COLD_START_POLICIES = ("fail_fast_warmup", "blocking_wake")


@dataclass
class ModelProfile:
    slug: str
    display_name: str
    hf_repo: str
    hf_filename: str
    engine: str = "llama-server"
    preferred_gpu: str = "L4"
    fallback_gpu: Optional[str] = "T4"
    context_length: int = 65536
    parallel_slots: int = 1
    kv_cache_type: str = "q8_0"
    enable_jinja: bool = True
    tool_call_parser: str = "hermes"
    extra_args: str = ""
    extra_body_json: str = "{}"
    is_default: bool = False
    enabled: bool = True
    notes: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OrchestratorConfig:
    cold_start_policy: str = "fail_fast_warmup"
    cu_hard_cap_min_balance: float = 15.0
    idle_ttl_t4_minutes: int = 15
    idle_ttl_l4_minutes: int = 10
    idle_ttl_a100_minutes: int = 5
    session_lock_ttl_minutes: int = 15
    max_nvme_models_gb: int = 45
    hf_token_encrypted: str = ""
    updated_at: str = field(default_factory=utc_now_iso)

    def idle_ttl_seconds_for_gpu(self, gpu: str) -> int:
        normalized = (gpu or "L4").upper()
        if normalized == "T4":
            return max(1, self.idle_ttl_t4_minutes) * 60
        if normalized == "A100":
            return max(1, self.idle_ttl_a100_minutes) * 60
        return max(1, self.idle_ttl_l4_minutes) * 60

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "cold_start_policy": self.cold_start_policy,
            "cu_hard_cap_min_balance": self.cu_hard_cap_min_balance,
            "idle_ttl_t4_minutes": self.idle_ttl_t4_minutes,
            "idle_ttl_l4_minutes": self.idle_ttl_l4_minutes,
            "idle_ttl_a100_minutes": self.idle_ttl_a100_minutes,
            "session_lock_ttl_minutes": self.session_lock_ttl_minutes,
            "max_nvme_models_gb": self.max_nvme_models_gb,
            "has_hf_token": bool(self.hf_token_encrypted),
            "updated_at": self.updated_at,
        }


DEFAULT_PROFILES: list[ModelProfile] = [
    ModelProfile(
        slug="qwen3.8-27b-abliterated",
        display_name="Qwen 3.8 27B Abliterated (Q4_K_M)",
        hf_repo="huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
        hf_filename="*Q4_K_M*.gguf",
        engine="llama-server",
        preferred_gpu="L4",
        fallback_gpu="T4",
        context_length=65536,
        parallel_slots=1,
        kv_cache_type="q8_0",
        enable_jinja=True,
        tool_call_parser="hermes",
        is_default=True,
        notes="Padrão recomendado em L4 (24 GB): ~16.8 GB em Q4, multimodal, 64k+ para Hermes Agent.",
    ),
    ModelProfile(
        slug="gemma4-31b-heretic",
        display_name="Gemma 4 31B Heretic (Q4_K_M)",
        hf_repo="Stabhappy/gemma-4-31B-it-heretic-Gguf",
        hf_filename="*Q4_K_M*.gguf",
        engine="llama-server",
        preferred_gpu="L4",
        fallback_gpu=None,
        context_length=65536,
        parallel_slots=1,
        kv_cache_type="q8_0",
        enable_jinja=True,
        tool_call_parser="hermes",
        notes="Excelente prosa, visão nativa e tool calling em L4 (24 GB).",
    ),
    ModelProfile(
        slug="gemma4-26b-a4b-heretic",
        display_name="Gemma 4 26B-A4B MoE Heretic (Q4_K_M)",
        hf_repo="mradermacher/gemma-4-26b-a4b-it-heretic-GGUF",
        hf_filename="*Q4_K_M*.gguf",
        engine="llama-server",
        preferred_gpu="L4",
        fallback_gpu="T4",
        context_length=65536,
        parallel_slots=1,
        kv_cache_type="q8_0",
        enable_jinja=True,
        tool_call_parser="hermes",
        notes="MoE (4B ativos por token): inferência muito rápida em T4/L4.",
    ),
    ModelProfile(
        slug="qwen3.6-14b-abliterated",
        display_name="Qwen 3.6 14B Abliterated (Q4_K_M)",
        hf_repo="mradermacher/Qwen3.6-14B-abliterated-GGUF",
        hf_filename="*Q4_K_M*.gguf",
        engine="llama-server",
        preferred_gpu="T4",
        fallback_gpu=None,
        context_length=65536,
        parallel_slots=1,
        kv_cache_type="q8_0",
        enable_jinja=True,
        tool_call_parser="hermes",
        notes="Opção econômica em T4 (16 GB): ~9 GB em Q4 com folga para 64k de contexto.",
    ),
    ModelProfile(
        slug="hermes3-70b-a100",
        display_name="Hermes 3 70B Instruct (Q4_K_M)",
        hf_repo="NousResearch/Hermes-3-Llama-3.1-70B-GGUF",
        hf_filename="*Q4_K_M*.gguf",
        engine="llama-server",
        preferred_gpu="A100",
        fallback_gpu="L4",
        context_length=65536,
        parallel_slots=1,
        kv_cache_type="q8_0",
        enable_jinja=True,
        tool_call_parser="hermes",
        notes="Finetune da Nous Research sem recusas para tarefas pesadas em A100 80 GB.",
    ),
]


class Repository:
    """Thread-safe SQLite repository using short-lived connections in WAL mode."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS model_profiles (
                    slug TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    hf_repo TEXT NOT NULL,
                    hf_filename TEXT NOT NULL,
                    engine TEXT NOT NULL DEFAULT 'llama-server',
                    preferred_gpu TEXT NOT NULL DEFAULT 'L4',
                    fallback_gpu TEXT,
                    context_length INTEGER NOT NULL DEFAULT 65536,
                    parallel_slots INTEGER NOT NULL DEFAULT 1,
                    kv_cache_type TEXT NOT NULL DEFAULT 'q8_0',
                    enable_jinja INTEGER NOT NULL DEFAULT 1,
                    tool_call_parser TEXT NOT NULL DEFAULT 'hermes',
                    extra_args TEXT NOT NULL DEFAULT '',
                    extra_body_json TEXT NOT NULL DEFAULT '{}',
                    is_default INTEGER NOT NULL DEFAULT 0,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    cold_start_policy TEXT NOT NULL DEFAULT 'fail_fast_warmup',
                    cu_hard_cap_min_balance REAL NOT NULL DEFAULT 15.0,
                    idle_ttl_t4_minutes INTEGER NOT NULL DEFAULT 15,
                    idle_ttl_l4_minutes INTEGER NOT NULL DEFAULT 10,
                    idle_ttl_a100_minutes INTEGER NOT NULL DEFAULT 5,
                    session_lock_ttl_minutes INTEGER NOT NULL DEFAULT 15,
                    max_nvme_models_gb INTEGER NOT NULL DEFAULT 45,
                    hf_token_encrypted TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS event_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    level TEXT NOT NULL,
                    component TEXT NOT NULL,
                    message TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                """
            )

            # Seed default settings row if missing
            row = conn.execute("SELECT id FROM app_settings WHERE id = 1").fetchone()
            if row is None:
                default_cfg = OrchestratorConfig()
                conn.execute(
                    """
                    INSERT INTO app_settings (
                        id, cold_start_policy, cu_hard_cap_min_balance,
                        idle_ttl_t4_minutes, idle_ttl_l4_minutes, idle_ttl_a100_minutes,
                        session_lock_ttl_minutes, max_nvme_models_gb,
                        hf_token_encrypted, updated_at
                    ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        default_cfg.cold_start_policy,
                        default_cfg.cu_hard_cap_min_balance,
                        default_cfg.idle_ttl_t4_minutes,
                        default_cfg.idle_ttl_l4_minutes,
                        default_cfg.idle_ttl_a100_minutes,
                        default_cfg.session_lock_ttl_minutes,
                        default_cfg.max_nvme_models_gb,
                        default_cfg.hf_token_encrypted,
                        default_cfg.updated_at,
                    ),
                )

            # Seed curated abliterated presets if table is empty
            count = conn.execute("SELECT COUNT(*) AS c FROM model_profiles").fetchone()["c"]
            if count == 0:
                for profile in DEFAULT_PROFILES:
                    self._insert_profile(conn, profile)

    @staticmethod
    def _insert_profile(conn: sqlite3.Connection, p: ModelProfile) -> None:
        conn.execute(
            """
            INSERT INTO model_profiles (
                slug, display_name, hf_repo, hf_filename, engine,
                preferred_gpu, fallback_gpu, context_length, parallel_slots,
                kv_cache_type, enable_jinja, tool_call_parser, extra_args,
                extra_body_json, is_default, enabled, notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                p.slug,
                p.display_name,
                p.hf_repo,
                p.hf_filename,
                p.engine,
                p.preferred_gpu,
                p.fallback_gpu,
                p.context_length,
                p.parallel_slots,
                p.kv_cache_type,
                int(p.enable_jinja),
                p.tool_call_parser,
                p.extra_args,
                p.extra_body_json,
                int(p.is_default),
                int(p.enabled),
                p.notes,
                p.created_at,
                p.updated_at,
            ),
        )

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> ModelProfile:
        return ModelProfile(
            slug=row["slug"],
            display_name=row["display_name"],
            hf_repo=row["hf_repo"],
            hf_filename=row["hf_filename"],
            engine=row["engine"],
            preferred_gpu=row["preferred_gpu"],
            fallback_gpu=row["fallback_gpu"],
            context_length=int(row["context_length"]),
            parallel_slots=int(row["parallel_slots"]),
            kv_cache_type=row["kv_cache_type"],
            enable_jinja=bool(row["enable_jinja"]),
            tool_call_parser=row["tool_call_parser"],
            extra_args=row["extra_args"],
            extra_body_json=row["extra_body_json"],
            is_default=bool(row["is_default"]),
            enabled=bool(row["enabled"]),
            notes=row["notes"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_profiles(self, enabled_only: bool = False) -> list[ModelProfile]:
        query = "SELECT * FROM model_profiles"
        if enabled_only:
            query += " WHERE enabled = 1"
        query += " ORDER BY is_default DESC, slug ASC"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
            return [self._row_to_profile(r) for r in rows]

    def get_profile(self, slug: str) -> Optional[ModelProfile]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_profiles WHERE slug = ?", (slug,)
            ).fetchone()
            return self._row_to_profile(row) if row else None

    def get_default_profile(self) -> Optional[ModelProfile]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_profiles WHERE enabled = 1 ORDER BY is_default DESC, slug ASC LIMIT 1"
            ).fetchone()
            return self._row_to_profile(row) if row else None

    def upsert_profile(self, profile: ModelProfile) -> ModelProfile:
        now = utc_now_iso()
        profile.updated_at = now
        with self._connect() as conn:
            if profile.is_default:
                conn.execute("UPDATE model_profiles SET is_default = 0")
            existing = conn.execute(
                "SELECT created_at FROM model_profiles WHERE slug = ?", (profile.slug,)
            ).fetchone()
            if existing:
                profile.created_at = existing["created_at"]
                conn.execute(
                    """
                    UPDATE model_profiles SET
                        display_name = ?, hf_repo = ?, hf_filename = ?, engine = ?,
                        preferred_gpu = ?, fallback_gpu = ?, context_length = ?,
                        parallel_slots = ?, kv_cache_type = ?, enable_jinja = ?,
                        tool_call_parser = ?, extra_args = ?, extra_body_json = ?,
                        is_default = ?, enabled = ?, notes = ?, updated_at = ?
                    WHERE slug = ?
                    """,
                    (
                        profile.display_name,
                        profile.hf_repo,
                        profile.hf_filename,
                        profile.engine,
                        profile.preferred_gpu,
                        profile.fallback_gpu,
                        profile.context_length,
                        profile.parallel_slots,
                        profile.kv_cache_type,
                        int(profile.enable_jinja),
                        profile.tool_call_parser,
                        profile.extra_args,
                        profile.extra_body_json,
                        int(profile.is_default),
                        int(profile.enabled),
                        profile.notes,
                        profile.updated_at,
                        profile.slug,
                    ),
                )
            else:
                profile.created_at = now
                self._insert_profile(conn, profile)
        return profile

    def delete_profile(self, slug: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM model_profiles WHERE slug = ?", (slug,))
            return cur.rowcount > 0

    def get_config(self) -> OrchestratorConfig:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM app_settings WHERE id = 1").fetchone()
            return OrchestratorConfig(
                cold_start_policy=row["cold_start_policy"],
                cu_hard_cap_min_balance=float(row["cu_hard_cap_min_balance"]),
                idle_ttl_t4_minutes=int(row["idle_ttl_t4_minutes"]),
                idle_ttl_l4_minutes=int(row["idle_ttl_l4_minutes"]),
                idle_ttl_a100_minutes=int(row["idle_ttl_a100_minutes"]),
                session_lock_ttl_minutes=int(row["session_lock_ttl_minutes"]),
                max_nvme_models_gb=int(row["max_nvme_models_gb"]),
                hf_token_encrypted=row["hf_token_encrypted"],
                updated_at=row["updated_at"],
            )

    def update_config(self, cfg: OrchestratorConfig) -> OrchestratorConfig:
        cfg.updated_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE app_settings SET
                    cold_start_policy = ?,
                    cu_hard_cap_min_balance = ?,
                    idle_ttl_t4_minutes = ?,
                    idle_ttl_l4_minutes = ?,
                    idle_ttl_a100_minutes = ?,
                    session_lock_ttl_minutes = ?,
                    max_nvme_models_gb = ?,
                    hf_token_encrypted = ?,
                    updated_at = ?
                WHERE id = 1
                """,
                (
                    cfg.cold_start_policy,
                    cfg.cu_hard_cap_min_balance,
                    cfg.idle_ttl_t4_minutes,
                    cfg.idle_ttl_l4_minutes,
                    cfg.idle_ttl_a100_minutes,
                    cfg.session_lock_ttl_minutes,
                    cfg.max_nvme_models_gb,
                    cfg.hf_token_encrypted,
                    cfg.updated_at,
                ),
            )
        return cfg

    def add_event(
        self,
        level: str,
        component: str,
        message: str,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO event_logs (level, component, message, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    level.upper(),
                    component,
                    message,
                    json.dumps(details or {}, ensure_ascii=False),
                    utc_now_iso(),
                ),
            )
            # Keep last 500 events to avoid unbounded SQLite growth
            conn.execute(
                """
                DELETE FROM event_logs
                WHERE id NOT IN (
                    SELECT id FROM event_logs ORDER BY id DESC LIMIT 500
                )
                """
            )

    def list_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM event_logs ORDER BY id DESC LIMIT ?", (max(1, min(limit, 200)),)
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "level": r["level"],
                    "component": r["component"],
                    "message": r["message"],
                    "details": json.loads(r["details_json"] or "{}"),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
