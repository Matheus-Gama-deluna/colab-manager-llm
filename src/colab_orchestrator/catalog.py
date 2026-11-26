"""Hugging Face catalog preview and import for public, single-file GGUFs."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote, unquote, urlsplit

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from colab_orchestrator.config import Settings
from colab_orchestrator.db import BASELINE_PROFILE, T4_BASELINE_PROFILE, ModelProfile
from colab_orchestrator.schemas import ProfileUpsertRequest, HF_REPO_PATTERN
from colab_orchestrator.security import require_bearer_auth
from colab_orchestrator.web_search import search_fingerprint

router = APIRouter(prefix="/api/catalog", dependencies=[Depends(require_bearer_auth)])
SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
SHA = re.compile(r"[a-f0-9]{40}")


class LinkRequest(BaseModel):
    url: str = Field(min_length=1, max_length=700)


class ImportRequest(LinkRequest):
    slug: str
    display_name: str
    preferred_gpu: str = "L4"
    context_length: int = 32768
    kv_cache_type: str = "q8_0"


def catalog_profile(profile: ModelProfile, settings: Settings) -> dict[str, Any]:
    result = profile.to_dict()
    benchmark = next(
        (candidate for candidate in (BASELINE_PROFILE, T4_BASELINE_PROFILE) if candidate.slug == profile.slug),
        None,
    )
    fields = (
        "hf_repo", "hf_filename", "hf_revision", "engine", "preferred_gpu", "context_length",
        "parallel_slots", "kv_cache_type", "enable_jinja", "extra_args", "extra_body_json",
    )
    result["validation"] = (
        "engine_benchmark"
        if benchmark and all(getattr(benchmark, name) == getattr(profile, name) for name in fields)
        else "experimental"
    )
    verified = {item.strip() for item in settings.catalog_verified_profiles.split(",")}
    if profile.hf_revision and f"{profile.slug}={search_fingerprint(profile)}" in verified:
        result["validation"] = "gateway_verified"
    return result


def parse_link(url: str) -> tuple[str, str, str]:
    message = "Use um link HTTPS do Hugging Face para um único arquivo GGUF de texto."
    try:
        link = urlsplit(url.strip())
    except ValueError as exc:
        raise HTTPException(422, message) from exc
    parts = unquote(link.path).strip("/").split("/")
    if link.scheme != "https" or link.netloc.lower() != "huggingface.co" or len(parts) < 5:
        raise HTTPException(422, message)
    owner, repo, operation, revision, *path = parts
    filename = "/".join(path)
    name = path[-1].lower()
    if (
        operation not in {"blob", "resolve"}
        or not HF_REPO_PATTERN.fullmatch(f"{owner}/{repo}")
        or not all(SEGMENT.fullmatch(part) for part in (owner, repo, revision, *path))
        or not name.endswith(".gguf")
        or name.startswith("mmproj")
        or re.search(r"-\d{5}-of-\d{5}\.gguf$", name)
        or len(filename) > 200
    ):
        raise HTTPException(422, message)
    return f"{owner}/{repo}", revision, filename


async def preview_gguf(url: str) -> dict[str, Any]:
    repo, revision, filename = parse_link(url)
    endpoint = f"https://huggingface.co/api/models/{repo}/revision/{quote(revision, safe='')}"
    try:
        async with httpx.AsyncClient(timeout=12, follow_redirects=False) as client:
            response = await client.get(endpoint, params={"blobs": "true"})
            if response.status_code in {401, 403, 404}:
                raise HTTPException(404, "Repositório público, revisão ou arquivo indisponível.")
            response.raise_for_status()
            info = response.json()
    except httpx.TransportError as exc:
        raise HTTPException(502, "Não foi possível conectar ao Hugging Face.") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(502, "O Hugging Face não devolveu os metadados do arquivo.") from exc
    if not isinstance(info, dict) or info.get("private") or info.get("gated"):
        raise HTTPException(422, "O worker suporta pesos públicos sem controle de acesso.")
    sha = info.get("sha")
    if not isinstance(sha, str) or not SHA.fullmatch(sha) or (SHA.fullmatch(revision) and sha != revision):
        raise HTTPException(502, "A revisão imutável dos pesos não foi confirmada.")
    file_info = next(
        (item for item in info.get("siblings") or [] if isinstance(item, dict) and item.get("rfilename") == filename),
        None,
    )
    if file_info is None:
        raise HTTPException(404, "O arquivo GGUF não existe nessa revisão.")
    size = file_info.get("size") or (file_info.get("lfs") or {}).get("size")
    if not isinstance(size, int) or size <= 0:
        raise HTTPException(502, "O tamanho dos pesos não foi confirmado.")
    quant = re.search(r"(?i)(?:^|[-.])((?:IQ|Q|TQ)\d[\w]*|F16|BF16|F32)\.gguf$", filename)
    return {
        "hf_repo": repo,
        "hf_filename": filename,
        "hf_revision": sha,
        "file_size_bytes": size,
        "quantization": quant.group(1).upper() if quant else None,
        "validation": "experimental",
        "pinned_url": f"https://huggingface.co/{repo}/blob/{sha}/{quote(filename)}",
    }


@router.post("/preview")
async def preview(payload: LinkRequest) -> dict[str, Any]:
    return await preview_gguf(payload.url)


@router.post("/import", status_code=201)
async def import_gguf(payload: ImportRequest, request: Request) -> dict[str, Any]:
    repo = request.app.state.repo
    metadata = await preview_gguf(payload.url)
    if payload.kv_cache_type not in {"f16", "q8_0", "q4_0"}:
        raise HTTPException(422, "Tipo de cache K/V inválido.")
    try:
        profile = ProfileUpsertRequest(
            slug=payload.slug,
            display_name=payload.display_name,
            preferred_gpu=payload.preferred_gpu,
            fallback_gpu=None,
            context_length=payload.context_length,
            kv_cache_type=payload.kv_cache_type,
            **{key: metadata[key] for key in ("hf_repo", "hf_filename", "hf_revision")},
        )
    except ValueError as exc:
        raise HTTPException(422, "Verifique o identificador, o nome, a GPU e o contexto.") from exc
    try:
        saved = repo.upsert_profile(
            ModelProfile(
                **profile.model_dump(),
                catalog_source="huggingface",
                file_size_bytes=metadata["file_size_bytes"],
            ),
            create_only=True,
        )
    except FileExistsError as exc:
        raise HTTPException(409, "Esse identificador já está em uso.") from exc
    return catalog_profile(saved, request.app.state.settings)
