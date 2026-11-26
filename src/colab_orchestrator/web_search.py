"""Bounded web search with server-side credentials and normalized sources."""

from __future__ import annotations

import hashlib
import json
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException

from colab_orchestrator.bootstrap_builder import LLAMA_CPP
from colab_orchestrator.config import Settings
from colab_orchestrator.db import ModelProfile

WEB_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Pesquisa informações públicas atuais. Envie somente termos de pesquisa públicos.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def search_fingerprint(profile: ModelProfile) -> str:
    fields = (
        "slug", "hf_repo", "hf_filename", "hf_revision", "engine", "preferred_gpu",
        "fallback_gpu", "context_length", "kv_cache_type", "parallel_slots", "enable_jinja",
        "extra_args", "extra_body_json",
    )
    data = [LLAMA_CPP, *(getattr(profile, field) for field in fields)]
    return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


def supports_search(profile: ModelProfile, settings: Settings) -> bool:
    if profile.engine != "llama-server" or not profile.enable_jinja:
        return False
    verified = {item.strip() for item in settings.web_search_verified_profiles.split(",")}
    return settings.dry_run or (
        bool(profile.hf_revision) and f"{profile.slug}={search_fingerprint(profile)}" in verified
    )


async def web_search(query: str, settings: Settings) -> list[dict[str, str]]:
    if settings.dry_run:
        return [{
            "title": "Google Colab · fonte simulada",
            "url": "https://research.google.com/colaboratory/faq.html",
            "snippet": "Resultado simulado para verificar o fluxo de pesquisa e fontes.",
        }]
    if not settings.brave_search_api_key:
        raise HTTPException(503, "Configure BRAVE_SEARCH_API_KEY para usar a busca web.")
    try:
        async with httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
            response = await client.get(
                "https://api.search.brave.com/res/v1/llm/context",
                headers={"X-Subscription-Token": settings.brave_search_api_key},
                params={"q": query, "maximum_number_of_tokens": 1800},
            )
            response.raise_for_status()
            results = response.json()["grounding"]["generic"]
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(502, "A busca web está indisponível. Tente novamente.") from exc
    if not isinstance(results, list):
        raise HTTPException(502, "O provedor devolveu um formato de busca inesperado.")

    sources = []
    seen = set()
    for result in results[:12]:
        if not isinstance(result, dict):
            continue
        url = result.get("url")
        if not isinstance(url, str) or len(url) > 2048 or url in seen:
            continue
        try:
            link = urlsplit(url)
        except ValueError:
            continue
        if link.scheme not in {"https", "http"} or not link.hostname or link.username or link.password:
            continue
        snippets = result.get("snippets") or []
        snippet = " ".join(s for s in snippets[:4] if isinstance(s, str)) if isinstance(snippets, list) else ""
        title = result.get("title")
        sources.append({
            "title": title[:200] if isinstance(title, str) and title else url,
            "url": url,
            "snippet": snippet[:1400],
        })
        seen.add(url)
        if len(sources) == 5:
            break
    return sources
