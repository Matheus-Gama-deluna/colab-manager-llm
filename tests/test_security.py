"""Unit tests for SecretVault encryption and Bearer token validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException

from colab_orchestrator.security import SecretVault, verify_api_key


class TestSecurity(unittest.TestCase):
    def test_vault_roundtrip_with_passphrase(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = SecretVault(
                master_key="my-custom-passphrase",
                fallback_key_file=Path(tmp) / ".vault.key",
            )
            secret = "hf_secret_token_12345"
            encrypted = vault.encrypt(secret)
            self.assertNotEqual(encrypted, secret)
            self.assertEqual(vault.decrypt(encrypted), secret)

    def test_vault_auto_generates_and_reuses_key_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / ".vault.key"
            vault1 = SecretVault(master_key="", fallback_key_file=key_file)
            encrypted = vault1.encrypt("hf_abc")
            self.assertTrue(key_file.exists())

            vault2 = SecretVault(master_key="", fallback_key_file=key_file)
            self.assertEqual(vault2.decrypt(encrypted), "hf_abc")

    def test_verify_api_key(self) -> None:
        verify_api_key("sk-test-123", "Bearer sk-test-123")
        with self.assertRaises(HTTPException) as ctx:
            verify_api_key("sk-test-123", "Bearer wrong")
        self.assertEqual(ctx.exception.status_code, 401)
        with self.assertRaises(HTTPException):
            verify_api_key("sk-test-123", None)


if __name__ == "__main__":
    unittest.main()
