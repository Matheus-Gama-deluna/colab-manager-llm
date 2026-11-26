"""SQLite persistence layer (WAL mode) with curated abliterated model presets."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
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
    hf_revision: Optional[str] = None
    catalog_source: str = "manual"
    file_size_bytes: Optional[int] = None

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


BASELINE_PROFILE = ModelProfile(
    slug="qwen3.5-9b-l4-128k",
    display_name="Qwen3.5 9B · L4 · 128k (Q4_K_M)",
    hf_repo="unsloth/Qwen3.5-9B-GGUF",
    hf_filename="Qwen3.5-9B-Q4_K_M.gguf",
    hf_revision="3885219b6810b007914f3a7950a8d1b469d598a5",
    preferred_gpu="L4",
    fallback_gpu=None,
    context_length=131072,
    extra_args="--fit off --batch-size 2048 --ubatch-size 512 --no-context-shift",
    extra_body_json='{"chat_template_kwargs":{"enable_thinking":false}}',
    is_default=True,
    catalog_source="preset",
    notes="Combinação validada com llama-server direto; integração pelo gateway em validação.",
)


T4_BASELINE_PROFILE = replace(
    BASELINE_PROFILE,
    slug="qwen3.5-4b-t4-128k",
    display_name="Qwen3.5 4B · T4 · 128k (Q4_K_M)",
    hf_repo="unsloth/Qwen3.5-4B-GGUF",
    hf_filename="Qwen3.5-4B-Q4_K_M.gguf",
    hf_revision="e87f176479d0855a907a41277aca2f8ee7a09523",
    preferred_gpu="T4",
    is_default=False,
)


DEFAULT_PROFILES: list[ModelProfile] = [
    BASELINE_PROFILE,
    T4_BASELINE_PROFILE,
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
        notes="Perfil experimental em L4 (24 GB): ~16.8 GB em Q4, multimodal, 64k+ para Hermes Agent.",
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


@dataclass(frozen=True)
class ManagedRuntime:
    session_name: str
    endpoint: Optional[str] = None
    previous_endpoints: tuple[str, ...] = ()
    settle_until: float = 0.0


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
                    updated_at TEXT NOT NULL,
                    hf_revision TEXT,
                    catalog_source TEXT NOT NULL DEFAULT 'manual',
                    file_size_bytes INTEGER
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

                CREATE TABLE IF NOT EXISTS managed_runtimes (
                    dry_run INTEGER PRIMARY KEY CHECK (dry_run IN (0, 1)),
                    session_name TEXT NOT NULL,
                    endpoint TEXT,
                    previous_endpoints_json TEXT NOT NULL,
                    settle_until REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS panel_conversations (
                    id TEXT PRIMARY KEY,
                    profile_slug TEXT NOT NULL,
                    title TEXT NOT NULL,
                    search_enabled INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS panel_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES panel_conversations(id) ON DELETE CASCADE,
                    request_id TEXT NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL,
                    attempt_id TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    UNIQUE(conversation_id, request_id)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS panel_one_pending_turn
                    ON panel_turns(conversation_id) WHERE status = 'pending';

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

            conn.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(model_profiles)")}
            upgrading = "hf_revision" not in columns
            if upgrading:
                conn.execute("ALTER TABLE model_profiles ADD COLUMN hf_revision TEXT")
            adding_catalog = "catalog_source" not in columns
            if adding_catalog:
                conn.execute("ALTER TABLE model_profiles ADD COLUMN catalog_source TEXT NOT NULL DEFAULT 'manual'")
                conn.executemany(
                    """UPDATE model_profiles SET catalog_source = 'preset'
                       WHERE slug = ? AND hf_repo = ? AND hf_filename = ?""",
                    [(p.slug, p.hf_repo, p.hf_filename) for p in DEFAULT_PROFILES],
                )
            if "file_size_bytes" not in columns:
                conn.execute("ALTER TABLE model_profiles ADD COLUMN file_size_bytes INTEGER")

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
                    self._insert_profile(conn, replace(profile, catalog_source="preset"))
            elif upgrading and not conn.execute(
                "SELECT 1 FROM model_profiles WHERE slug = ?", (BASELINE_PROFILE.slug,)
            ).fetchone():
                self._insert_profile(conn, replace(BASELINE_PROFILE, is_default=False))
            if count and adding_catalog and not conn.execute(
                "SELECT 1 FROM model_profiles WHERE slug = ?", (T4_BASELINE_PROFILE.slug,)
            ).fetchone():
                self._insert_profile(conn, T4_BASELINE_PROFILE)

    @staticmethod
    def _insert_profile(conn: sqlite3.Connection, p: ModelProfile) -> None:
        conn.execute(
            """
            INSERT INTO model_profiles (
                slug, display_name, hf_repo, hf_filename, engine,
                preferred_gpu, fallback_gpu, context_length, parallel_slots,
                kv_cache_type, enable_jinja, tool_call_parser, extra_args,
                extra_body_json, is_default, enabled, notes, created_at, updated_at, hf_revision,
                catalog_source, file_size_bytes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                p.hf_revision,
                p.catalog_source,
                p.file_size_bytes,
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
            hf_revision=row["hf_revision"],
            catalog_source=row["catalog_source"],
            file_size_bytes=row["file_size_bytes"],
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

    def upsert_profile(self, profile: ModelProfile, *, create_only: bool = False) -> ModelProfile:
        now = utc_now_iso()
        profile.updated_at = now
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if create_only and conn.execute(
                "SELECT 1 FROM model_profiles WHERE slug = ?", (profile.slug,)
            ).fetchone():
                raise FileExistsError(profile.slug)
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
                        is_default = ?, enabled = ?, notes = ?, updated_at = ?, hf_revision = ?,
                        catalog_source = ?, file_size_bytes = ?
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
                        profile.hf_revision,
                        profile.catalog_source,
                        profile.file_size_bytes,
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

    def get_managed_runtime(self, dry_run: bool) -> Optional[ManagedRuntime]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM managed_runtimes WHERE dry_run = ?", (int(dry_run),)
            ).fetchone()
            if row is None:
                return None
            return ManagedRuntime(
                session_name=row["session_name"],
                endpoint=row["endpoint"],
                previous_endpoints=tuple(json.loads(row["previous_endpoints_json"])),
                settle_until=row["settle_until"],
            )

    def save_managed_runtime(self, dry_run: bool, runtime: ManagedRuntime) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO managed_runtimes (dry_run, session_name, endpoint, previous_endpoints_json, settle_until)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(dry_run) DO UPDATE SET
                    session_name=excluded.session_name, endpoint=excluded.endpoint,
                    previous_endpoints_json=excluded.previous_endpoints_json, settle_until=excluded.settle_until
                """,
                (int(dry_run), runtime.session_name, runtime.endpoint,
                 json.dumps(runtime.previous_endpoints), runtime.settle_until),
            )

    def clear_managed_runtime(self, dry_run: bool) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM managed_runtimes WHERE dry_run = ?", (int(dry_run),))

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

    def create_conversation(self, conversation_id: str, profile_slug: str, search: bool) -> dict:
        now = utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                """INSERT INTO panel_conversations
                   (id, profile_slug, title, search_enabled, created_at, updated_at)
                   VALUES (?, ?, 'Nova conversa', ?, ?, ?) RETURNING *""",
                (conversation_id, profile_slug, int(search), now, now),
            ).fetchone()
        return dict(row)

    def list_conversations(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM panel_conversations ORDER BY updated_at DESC, id LIMIT 100"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM panel_conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        return dict(row) if row else None

    def set_conversation_search(self, conversation_id: str, enabled: bool) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE panel_conversations SET search_enabled = ?, updated_at = ? WHERE id = ?",
                (int(enabled), utc_now_iso(), conversation_id),
            )

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._connect() as conn:
            return conn.execute(
                """DELETE FROM panel_conversations WHERE id = ? AND NOT EXISTS (
                    SELECT 1 FROM panel_turns WHERE conversation_id = ? AND status = 'pending'
                    AND started_at > ?
                )""",
                (conversation_id, conversation_id, time.time() - 1800),
            ).rowcount == 1

    def list_turns(self, conversation_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT request_id, user_text, assistant_text, sources_json, status, started_at
                   FROM panel_turns WHERE conversation_id = ? ORDER BY id""",
                (conversation_id,),
            ).fetchall()
        return [
            {
                "request_id": row["request_id"],
                "user_text": row["user_text"],
                "assistant_text": row["assistant_text"],
                "sources": json.loads(row["sources_json"]),
                "status": (
                    "failed" if row["status"] == "pending" and row["started_at"] <= time.time() - 1800
                    else row["status"]
                ),
            }
            for row in rows
        ]

    def begin_turn(self, conversation_id: str, request_id: str, text: str, attempt: str) -> str:
        now = time.time()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT id FROM panel_conversations WHERE id = ?", (conversation_id,)).fetchone() is None:
                return "missing"
            conn.execute(
                """UPDATE panel_turns SET status = 'failed'
                   WHERE conversation_id = ? AND status = 'pending' AND started_at <= ?""",
                (conversation_id, now - 1800),
            )
            row = conn.execute(
                "SELECT * FROM panel_turns WHERE conversation_id = ? AND request_id = ?",
                (conversation_id, request_id),
            ).fetchone()
            if row and row["user_text"] != text:
                return "conflict"
            if row and row["status"] == "complete":
                return "complete"
            if conn.execute(
                "SELECT id FROM panel_turns WHERE conversation_id = ? AND status = 'pending'",
                (conversation_id,),
            ).fetchone():
                return "busy"
            if row:
                # A retry is a new attempt at the original message, ordered after current history.
                conn.execute("DELETE FROM panel_turns WHERE id = ?", (row["id"],))
            conn.execute(
                """INSERT INTO panel_turns
                   (conversation_id, request_id, user_text, status, attempt_id, started_at)
                   VALUES (?, ?, ?, 'pending', ?, ?)""",
                (conversation_id, request_id, text, attempt, now),
            )
            title = " ".join(text[:160].split())[:70] or "Nova conversa"
            conn.execute(
                """UPDATE panel_conversations
                   SET updated_at = ?, title = CASE WHEN title = 'Nova conversa' THEN ? ELSE title END
                   WHERE id = ?""",
                (utc_now_iso(), title, conversation_id),
            )
        return "started"

    def finish_turn(
        self, conversation_id: str, request_id: str, attempt: str,
        answer: Optional[str] = None, sources: Optional[list[dict]] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """UPDATE panel_turns SET status = ?, assistant_text = ?, sources_json = ?
                   WHERE conversation_id = ? AND request_id = ? AND attempt_id = ? AND status = 'pending'""",
                ("complete" if answer is not None else "failed", answer, json.dumps(sources or []),
                 conversation_id, request_id, attempt),
            )
