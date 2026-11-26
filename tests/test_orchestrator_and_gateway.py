"""Integration tests for FastAPI gateway, Fail-Fast 503, Blocking Wake, Session Lock, Hard Cap, and CRUD."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from colab_orchestrator.config import Settings
from colab_orchestrator.main import create_app


class TestOrchestratorAndGateway(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        data_dir = Path(self._tmpdir.name)
        self.settings = Settings(
            master_api_key="sk-test-secret",
            vault_master_key="test-vault-passphrase",
            data_dir=data_dir,
            database_path=data_dir / "test.db",
            dry_run=True,
            watchdog_interval_seconds=3600,
        )
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)
        self.headers = {"Authorization": "Bearer sk-test-secret"}

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_agent_control_and_openai_stream_use_separate_credentials(self) -> None:
        app = create_app(replace(self.settings, inference_api_key="sk-agent-inference"))
        inference_headers = {"Authorization": "Bearer sk-agent-inference"}
        model = "qwen3.5-9b-l4-128k"
        payload = {"model": model, "messages": [{"role": "user", "content": "Olá"}], "stream": True}
        with TestClient(app) as client:
            self.assertEqual(client.get("/v1/models", headers=self.headers).status_code, 401)
            self.assertEqual(client.get("/api/status", headers=inference_headers).status_code, 401)
            self.assertEqual(
                client.post("/api/runtime/down", headers=inference_headers).status_code, 401,
            )
            models = client.get("/v1/models", headers=inference_headers).json()["data"]
            self.assertIn(model, {entry["id"] for entry in models})
            up = client.post("/api/runtime/up", headers=self.headers, json={"profile_slug": model})
            self.assertEqual(up.status_code, 200)
            self.assertEqual(up.json()["status"]["status"], "READY")
            with client.stream("POST", "/v1/chat/completions", json=payload,
                               headers={**inference_headers, "X-Session-Id": "agent-turn"}) as stream:
                self.assertEqual(stream.status_code, 200)
                self.assertTrue(stream.headers["content-type"].startswith("text/event-stream"))
                events = [line[6:] for line in stream.iter_lines() if line.startswith("data: ")]
            self.assertEqual(events[-1], "[DONE]")
            chunks = [json.loads(event) for event in events[:-1]]
            self.assertTrue(all(chunk["object"] == "chat.completion.chunk" for chunk in chunks))
            self.assertTrue(all(chunk["model"] == model for chunk in chunks))
            self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
            self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
            response = client.post("/v1/chat/completions", json=payload,
                                   headers={**inference_headers, "X-Session-Id": "another-agent"})
            self.assertEqual(response.status_code, 409)
            down = client.post("/api/runtime/down", headers=self.headers)
            self.assertEqual(down.status_code, 200)
            self.assertEqual(down.json()["status"]["status"], "SLEEPING")

    def test_dashboard_and_health(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["runtime"], "SLEEPING")

        html = self.client.get("/")
        self.assertEqual(html.status_code, 200)
        self.assertIn("Colab LLM Orchestrator", html.text)
        self.assertNotIn("cdn.tailwindcss.com", html.text)
        stylesheet = self.client.get("/static/panel.css")
        self.assertEqual(stylesheet.status_code, 200)
        self.assertIn("text/css", stylesheet.headers["content-type"])

    def test_v1_models_always_lists_catalog_even_when_sleeping(self) -> None:
        unauth = self.client.get("/v1/models")
        self.assertEqual(unauth.status_code, 401)

        resp = self.client.get("/v1/models", headers=self.headers)
        self.assertEqual(resp.status_code, 200)
        ids = [m["id"] for m in resp.json()["data"]]
        self.assertIn("qwen3.8-27b-abliterated", ids)
        self.assertIn("gemma4-31b-heretic", ids)

    def test_fail_fast_returns_503_with_retry_after(self) -> None:
        resp = self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json={
                "model": "qwen3.8-27b-abliterated",
                "messages": [{"role": "user", "content": "oi"}],
            },
        )
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.headers.get("retry-after"), "90")
        self.assertEqual(resp.json()["error"]["code"], "colab_warming_up")

    def test_blocking_wake_and_session_lock_protection(self) -> None:
        # Wake runtime via blocking policy header with Hermes session ID
        resp = self.client.post(
            "/v1/chat/completions",
            headers={
                **self.headers,
                "X-Cold-Start-Policy": "blocking_wake",
                "X-Session-Id": "hermes-session-1",
            },
            json={
                "model": "qwen3.8-27b-abliterated",
                "messages": [{"role": "user", "content": "oi"}],
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("[DRY_RUN]", resp.json()["choices"][0]["message"]["content"])

        # A different client trying to swap to another model while locked gets 409 Conflict
        conflict = self.client.post(
            "/v1/chat/completions",
            headers={**self.headers, "X-Session-Id": "other-client"},
            json={
                "model": "gemma4-31b-heretic",
                "messages": [{"role": "user", "content": "trocar"}],
            },
        )
        self.assertEqual(conflict.status_code, 409)

        # Unlocking allows normal swap
        unlock = self.client.post("/api/runtime/unlock", headers=self.headers)
        self.assertEqual(unlock.status_code, 200)
        ok_swap = self.client.post(
            "/v1/chat/completions",
            headers={**self.headers, "X-Session-Id": "other-client", "X-Cold-Start-Policy": "blocking_wake"},
            json={
                "model": "gemma4-31b-heretic",
                "messages": [{"role": "user", "content": "agora vai"}],
            },
        )
        self.assertEqual(ok_swap.status_code, 200)

    def test_hard_cap_blocks_provisioning(self) -> None:
        # Simulate low CU balance below configured Hard Cap
        self.app.state.orchestrator.state.usage_balance_cu = 8.0
        resp = self.client.post(
            "/api/runtime/up",
            headers=self.headers,
            json={"profile_slug": "qwen3.8-27b-abliterated"},
        )
        self.assertEqual(resp.status_code, 429)
        self.assertIn("Hard Cap", resp.json()["detail"])

    def test_profile_crud_and_settings_update(self) -> None:
        create = self.client.post(
            "/api/profiles",
            headers=self.headers,
            json={
                "slug": "custom-abliterated-test",
                "display_name": "Custom Abliterated Test",
                "hf_repo": "huihui-ai/test-model-GGUF",
                "hf_filename": "*Q4_K_M*.gguf",
                "preferred_gpu": "T4",
                "context_length": 65536,
            },
        )
        self.assertEqual(create.status_code, 200)

        patch = self.client.patch(
            "/api/settings",
            headers=self.headers,
            json={
                "cold_start_policy": "blocking_wake",
                "cu_hard_cap_min_balance": 20.0,
                "hf_token": "hf_test_secret_value",
            },
        )
        self.assertEqual(patch.status_code, 200)
        self.assertTrue(patch.json()["has_hf_token"])
        self.assertEqual(patch.json()["cu_hard_cap_min_balance"], 20.0)

        delete = self.client.delete("/api/profiles/custom-abliterated-test", headers=self.headers)
        self.assertEqual(delete.status_code, 200)

    def test_watchdog_stops_idle_runtime(self) -> None:
        # Wake runtime
        self.client.post(
            "/api/runtime/up",
            headers=self.headers,
            json={"profile_slug": "qwen3.6-14b-abliterated"},
        )
        orch = self.app.state.orchestrator
        self.assertEqual(orch.state.status.value, "READY")
        # Force idle timestamp older than T4 TTL (15 min)
        orch.state.last_activity_ts -= 2000
        asyncio.run(self.app.state.watchdog.run_once())
        self.assertEqual(orch.state.status.value, "SLEEPING")


if __name__ == "__main__":
    unittest.main()
