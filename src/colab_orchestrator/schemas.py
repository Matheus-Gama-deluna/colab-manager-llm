"""Pydantic request/response schemas with strict validation."""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, Field, validator

from colab_orchestrator.db import (
    ALLOWED_COLD_START_POLICIES,
    ALLOWED_ENGINES,
    ALLOWED_GPUS,
)

SLUG_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,79}$")
HF_REPO_PATTERN = re.compile(r"^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$")


class ProfileUpsertRequest(BaseModel):
    slug: str = Field(..., description="Identificador único usado no campo 'model' da API OpenAI")
    display_name: str = Field(..., min_length=2, max_length=120)
    hf_repo: str = Field(..., description="Repositório Hugging Face no formato org/repo")
    hf_filename: str = Field(..., min_length=1, max_length=200)
    hf_revision: Optional[str] = Field(default=None, pattern=r"^[a-fA-F0-9]{40}$")
    engine: str = Field(default="llama-server")
    preferred_gpu: str = Field(default="L4")
    fallback_gpu: Optional[str] = Field(default="T4")
    context_length: int = Field(default=65536, ge=4096, le=262144)
    parallel_slots: int = Field(default=1, ge=1, le=8)
    kv_cache_type: str = Field(default="q8_0")
    enable_jinja: bool = Field(default=True)
    tool_call_parser: str = Field(default="hermes")
    extra_args: str = Field(default="")
    extra_body_json: str = Field(default="{}")
    is_default: bool = Field(default=False)
    enabled: bool = Field(default=True)
    notes: str = Field(default="")

    @validator("slug")
    def validate_slug(cls, value: str) -> str:
        if not SLUG_PATTERN.match(value):
            raise ValueError("Slug deve conter apenas letras, números, '.', '_' ou '-'.")
        return value

    @validator("hf_repo")
    def validate_hf_repo(cls, value: str) -> str:
        if not HF_REPO_PATTERN.match(value):
            raise ValueError("hf_repo deve seguir o formato 'owner/repository'.")
        return value

    @validator("engine")
    def validate_engine(cls, value: str) -> str:
        if value not in ALLOWED_ENGINES:
            raise ValueError(f"Engine inválido. Use um de: {ALLOWED_ENGINES}")
        return value

    @validator("preferred_gpu")
    def validate_preferred_gpu(cls, value: str) -> str:
        upper = value.upper()
        if upper not in ALLOWED_GPUS:
            raise ValueError(f"GPU inválida. Use uma de: {ALLOWED_GPUS}")
        return upper

    @validator("fallback_gpu")
    def validate_fallback_gpu(cls, value: Optional[str]) -> Optional[str]:
        if value is None or value == "":
            return None
        upper = value.upper()
        if upper not in ALLOWED_GPUS:
            raise ValueError(f"Fallback GPU inválida. Use uma de: {ALLOWED_GPUS}")
        return upper


class SettingsUpdateRequest(BaseModel):
    cold_start_policy: Optional[str] = None
    cu_hard_cap_min_balance: Optional[float] = Field(default=None, ge=0.0, le=5000.0)
    idle_ttl_t4_minutes: Optional[int] = Field(default=None, ge=1, le=240)
    idle_ttl_l4_minutes: Optional[int] = Field(default=None, ge=1, le=240)
    idle_ttl_a100_minutes: Optional[int] = Field(default=None, ge=1, le=240)
    session_lock_ttl_minutes: Optional[int] = Field(default=None, ge=0, le=240)
    max_nvme_models_gb: Optional[int] = Field(default=None, ge=10, le=200)
    hf_token: Optional[str] = None

    @validator("cold_start_policy")
    def validate_policy(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and value not in ALLOWED_COLD_START_POLICIES:
            raise ValueError(f"Política inválida. Use uma de: {ALLOWED_COLD_START_POLICIES}")
        return value


class RuntimeWakeRequest(BaseModel):
    profile_slug: Optional[str] = None
    gpu_override: Optional[str] = None

    @validator("gpu_override")
    def validate_gpu_override(cls, value: Optional[str]) -> Optional[str]:
        if value is None or value == "":
            return None
        upper = value.upper()
        if upper not in ALLOWED_GPUS:
            raise ValueError(f"GPU inválida. Use uma de: {ALLOWED_GPUS}")
        return upper
