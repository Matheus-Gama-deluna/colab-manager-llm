"""Regression tests for the panel pilot and the OpenAI-compatible tool loop."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

from colab_orchestrator.config import Settings
from colab_orchestrator.db import BASELINE_PROFILE
from colab_orchestrator.main import create_app
from colab_orchestrator.orchestrator import RuntimeStatus
from colab_orchestrator.web_search import search_fingerprint

KEY = "sk-pilot-admin-test"
INFERENCE_KEY = "sk-pilot-inference-test"
HEADERS = {"Authorization": f"Bearer {KEY}"}
PROFILE = BASELINE_PROFILE.slug
LINK = "https://huggingface.co/example/public-gguf/blob/main/example-Q4_K_M.gguf"
REVISION = "d" * 40


class PanelPilotTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.data = Path(self.directory.name)

    def app(self, dry=True):
        return create_app(Settings(
            dry_run=dry, master_api_key=KEY, inference_api_key=INFERENCE_KEY,
            data_dir=self.data, database_path=self.data / "pilot.sqlite",
            web_search_verified_profiles=f"{PROFILE}={search_fingerprint(BASELINE_PROFILE)}",
        ))

    def start(self, client, slug=PROFILE):
        response = client.post("/api/runtime/up", headers=HEADERS, json={"profile_slug": slug})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"]["status"], "READY")

    def conversation(self, client):
        response = client.post("/api/chat/conversations", headers=HEADERS, json={"profile_slug": PROFILE})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertTrue(response.json()["search_enabled"])
        return "/api/chat/conversations/" + response.json()["id"]

    def post_turn(self, client, conversation, text, turn_id=None):
        return client.post(conversation + "/turns", headers=HEADERS, json={
            "request_id": turn_id or str(uuid4()), "text": text,
        })

    def test_panel_lifecycle_search_history_and_retry(self):
        first_app = self.app()
        with TestClient(first_app) as client:
            self.assertIn("Chat no Colab", client.get("/").text)
            self.assertEqual(client.get("/static/pilot.js").status_code, 200)
            self.assertEqual(client.get("/api/chat/conversations").status_code, 401)
            self.assertEqual(client.get("/api/chat/conversations", headers={
                "Authorization": f"Bearer {INFERENCE_KEY}",
            }).status_code, 401)
            conversation = self.conversation(client)
            response = self.post_turn(client, conversation, "Olá")
            self.assertEqual(response.status_code, 503)
            self.assertIn("Retry-After", response.headers)
            self.assertEqual(first_app.state.orchestrator.state.status, RuntimeStatus.SLEEPING)
            self.start(client)
            turn_id = str(uuid4())
            text = "Pesquise informações atuais"
            response = self.post_turn(client, conversation, text, turn_id)
            self.assertIn("event: search", response.text)
            self.assertIn("event: done", response.text)
            self.assertIn("fonte simulada", response.text)
            repeated = self.post_turn(client, conversation, text, turn_id)
            self.assertEqual(repeated.json()["status"], "complete")
            self.assertEqual(self.post_turn(client, conversation, "Outra mensagem", turn_id).status_code, 409)
            self.assertFalse(client.patch(conversation, headers=HEADERS, json={
                "search_enabled": False,
            }).json()["search_enabled"])
            self.assertEqual(client.post("/api/runtime/down", headers=HEADERS).status_code, 200)
        with TestClient(self.app()) as client:
            saved = client.get(conversation, headers=HEADERS).json()
            self.assertEqual(len(saved["turns"]), 1)
            self.assertEqual(len(saved["turns"][0]["sources"]), 1)
            self.assertFalse(saved["search_enabled"])
            self.start(client)
            response = self.post_turn(client, conversation, "Pesquise novamente hoje")
            self.assertNotIn("event: search", response.text)
            self.assertIn("histórico", response.text)

    def test_failed_provider_turn_can_retry(self):
        with TestClient(self.app()) as client:
            conversation = self.conversation(client)
            self.start(client)
            turn_id = str(uuid4())
            from fastapi import HTTPException
            with patch("colab_orchestrator.panel_chat.web_search", new=AsyncMock(
                side_effect=HTTPException(502, "Provedor indisponível"),
            )):
                result = self.post_turn(client, conversation, "Use a busca", turn_id)
            self.assertIn("event: error", result.text)
            self.assertNotIn("event: done", result.text)
            state = client.get(conversation, headers=HEADERS).json()["turns"]
            self.assertEqual([turn["status"] for turn in state], ["failed"])
            self.assertIn("event: done", self.post_turn(client, conversation, "Use a busca", turn_id).text)
            state = client.get(conversation, headers=HEADERS).json()["turns"]
            self.assertEqual([turn["status"] for turn in state], ["complete"])

    def test_immutable_import_and_catalog(self):
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json={
            "sha": REVISION, "private": False, "gated": False,
            "siblings": [{"rfilename": "example-Q4_K_M.gguf", "size": 4100000000}],
        }))
        make_client = httpx.AsyncClient
        with TestClient(self.app()) as client:
            with patch("colab_orchestrator.catalog.httpx.AsyncClient",
                       side_effect=lambda **kwargs: make_client(transport=transport, **kwargs)) as outbound:
                bad = client.post("/api/catalog/preview", headers=HEADERS, json={
                    "url": "https://example.com/org/repo/blob/main/weights.gguf",
                })
                self.assertEqual(bad.status_code, 422)
                self.assertEqual(outbound.call_count, 0)
                preview = client.post("/api/catalog/preview", headers=HEADERS, json={"url": LINK})
                self.assertEqual(preview.status_code, 200, preview.text)
                self.assertEqual(preview.json()["quantization"], "Q4_K_M")
                payload = {"url": preview.json()["pinned_url"], "slug": "imported-gguf",
                           "display_name": "Imported GGUF", "preferred_gpu": "T4"}
                imported = client.post("/api/catalog/import", headers=HEADERS, json=payload)
                self.assertEqual(imported.status_code, 201, imported.text)
                self.assertEqual(imported.json()["hf_revision"], REVISION)
                self.assertEqual(imported.json()["validation"], "experimental")
                self.assertEqual(client.post("/api/catalog/import", headers=HEADERS, json=payload).status_code, 409)
            self.assertEqual(client.get("/api/status", headers=HEADERS).json()["status"], "SLEEPING")
            profiles = {row["slug"]: row for row in client.get("/api/profiles", headers=HEADERS).json()}
            self.assertEqual(profiles["imported-gguf"]["file_size_bytes"], 4100000000)
            self.assertEqual(profiles["qwen3.5-4b-t4-128k"]["validation"], "engine_benchmark")
            self.start(client, "imported-gguf")

    def test_gateway_tool_stream_and_followup_contract(self):
        app = self.app(False)
        orch = app.state.orchestrator
        orch.state.status = RuntimeStatus.READY
        orch.state.active_profile_slug = PROFILE
        orch.state.active_gpu = "L4"
        orch.state.started_at = "fixture-runtime"
        requests = []

        def sse(*objects):
            return ("".join("data: " + json.dumps(item) + "\r\n\r\n" for item in objects)
                    + "data: [DONE]\r\n\r\n").encode()

        def upstream(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                payload = sse(
                    {"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "id": "call1", "function": {"name": "web_", "arguments": '{"que'}},
                    ]}}]},
                    {"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "function": {"name": "search", "arguments": 'ry":"GPU"}'}},
                    ]}, "finish_reason": "tool_calls"}]},
                )
            else:
                payload = sse(
                    {"choices": [{"delta": {"content": "A resposta [1]"}, "finish_reason": "stop"}],
                     "timings": {"cache_n": 20}},
                )
            return httpx.Response(200, content=payload, headers={"Content-Type": "text/event-stream"})

        make_client = httpx.AsyncClient
        search = AsyncMock(return_value=[{"title": "Fonte", "url": "https://example.com/info", "snippet": "GPU"}])
        with (
            patch.object(orch.driver, "is_tunnel_alive", return_value=True),
            patch("colab_orchestrator.gateway.httpx.AsyncClient", side_effect=lambda **kwargs: make_client(
                transport=httpx.MockTransport(upstream), **kwargs,
            )),
            patch("colab_orchestrator.panel_chat.web_search", new=search),
        ):
            client = TestClient(app)
            conversation = self.conversation(client)
            response = self.post_turn(client, conversation, "Qual GPU é o lançamento recente?")
        self.assertIn("event: done", response.text)
        self.assertIn("event: metrics", response.text)
        self.assertIn("https://example.com/info", response.text)
        search.assert_awaited_once()
        self.assertEqual(search.call_args.args[0], "GPU")
        self.assertEqual(requests[0]["tool_choice"], "auto")
        self.assertEqual(requests[1]["tool_choice"], "none")
        self.assertEqual(requests[1]["messages"][-1]["tool_call_id"], "call1")
        self.assertEqual(orch.state.in_flight_requests, 0)

    def test_incomplete_search_request_does_not_execute(self):
        app = self.app(False)
        orch = app.state.orchestrator
        orch.state.status = RuntimeStatus.READY
        orch.state.active_profile_slug = PROFILE
        orch.state.active_gpu = "L4"
        partial = (
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"incomplete",'
            b'"function":{"name":"web_search","arguments":"{"}}]}}]}\n\n'
        )
        transport = httpx.MockTransport(lambda request: httpx.Response(
            200, content=partial, headers={"Content-Type": "text/event-stream"},
        ))
        make_client = httpx.AsyncClient
        search = AsyncMock()
        with (
            patch.object(orch.driver, "is_tunnel_alive", return_value=True),
            patch("colab_orchestrator.gateway.httpx.AsyncClient",
                  side_effect=lambda **kwargs: make_client(transport=transport, **kwargs)),
            patch("colab_orchestrator.panel_chat.web_search", new=search),
        ):
            client = TestClient(app)
            conversation = self.conversation(client)
            response = self.post_turn(client, conversation, "Pesquise as GPUs")
            saved = client.get(conversation, headers=HEADERS).json()
        self.assertIn("event: error", response.text)
        self.assertEqual(saved["turns"][0]["status"], "failed")
        self.assertEqual(orch.state.in_flight_requests, 0)
        search.assert_not_awaited()
