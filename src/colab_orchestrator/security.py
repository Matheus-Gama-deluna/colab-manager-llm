"""Encryption vault for stored secrets (e.g. HF_TOKEN) and Bearer authentication."""

from __future__ import annotations

import base64
import hashlib
import hmac
from pathlib import Path
from typing import Optional

from cryptography.fernet import Fernet, InvalidToken
from fastapi import Header, HTTPException, Request, status


class SecretVault:
    """Encrypts and decrypts secrets at rest using Fernet (AES-128-CBC + HMAC-SHA256)."""

    def __init__(self, master_key: str, fallback_key_file: Path) -> None:
        raw_key = self._resolve_key(master_key, fallback_key_file)
        self._fernet = Fernet(raw_key)

    @staticmethod
    def _resolve_key(master_key: str, fallback_key_file: Path) -> bytes:
        cleaned = master_key.strip()
        if cleaned:
            try:
                # Accept a valid Fernet key directly
                Fernet(cleaned.encode("utf-8"))
                return cleaned.encode("utf-8")
            except Exception:
                # Derive a valid 32-byte urlsafe base64 key from arbitrary passphrase
                digest = hashlib.sha256(cleaned.encode("utf-8")).digest()
                return base64.urlsafe_b64encode(digest)

        fallback_key_file.parent.mkdir(parents=True, exist_ok=True)
        if fallback_key_file.exists():
            return fallback_key_file.read_bytes().strip()

        generated = Fernet.generate_key()
        fallback_key_file.write_bytes(generated)
        try:
            fallback_key_file.chmod(0o600)
        except OSError:
            pass
        return generated

    def encrypt(self, plaintext: str) -> str:
        if not plaintext:
            return ""
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")

    def decrypt(self, ciphertext: str) -> str:
        if not ciphertext:
            return ""
        try:
            return self._fernet.decrypt(ciphertext.encode("utf-8")).decode("utf-8")
        except InvalidToken as exc:
            raise ValueError("Failed to decrypt stored secret: invalid vault key") from exc


def verify_api_key(expected_key: str, authorization: Optional[str]) -> None:
    """Constant-time Bearer token validation."""
    if not expected_key:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization Bearer token.",
        )
    provided = authorization[len("Bearer ") :].strip()
    if not hmac.compare_digest(provided.encode("utf-8"), expected_key.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )


_EXAMPLE_ADMIN_KEYS = {"sk-colab-dev-change-me", "sk-colab-troque-esta-chave-antes-de-usar"}


async def require_bearer_auth(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> None:
    settings = request.app.state.settings
    expected = settings.master_api_key
    if not expected or (not settings.dry_run and expected in _EXAMPLE_ADMIN_KEYS):
        raise HTTPException(status_code=503, detail="Configure uma MASTER_API_KEY exclusiva.")
    verify_api_key(expected, authorization)


async def require_inference_auth(
    request: Request, authorization: Optional[str] = Header(default=None),
) -> None:
    settings = request.app.state.settings
    expected = settings.inference_api_key or (settings.master_api_key if settings.dry_run else "")
    if not expected or (not settings.dry_run and (
        expected == settings.master_api_key or not settings.master_api_key
        or settings.master_api_key in _EXAMPLE_ADMIN_KEYS
    )):
        raise HTTPException(status_code=503, detail="Configure uma INFERENCE_API_KEY distinta da chave administrativa.")
    verify_api_key(expected, authorization)
