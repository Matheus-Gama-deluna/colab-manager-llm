"""Regression tests for lifecycle, admission and upstream handling without remote GPUs."""

import asyncio
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import DEFAULT, patch

import httpx
from fastapi.testclient import TestClient

from colab_orchestrator.bootstrap_builder import WORKER_STARTED, build_worker_bootstrap_script
from colab_orchestrator.colab_driver import (
    ColabDriverError, SessionAssignment, UsageSnapshot, parse_sessions_output, parse_usage_output,
)
from colab_orchestrator.config import Settings
from colab_orchestrator.db import BASELINE_PROFILE, ManagedRuntime, Repository
from colab_orchestrator.main import create_app
from colab_orchestrator.orchestrator import BudgetCapExceededError, RuntimeStatus


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        directory = Path(self.temporary.name)
        self.settings = Settings(
            dry_run=True, master_api_key="local-admin", inference_api_key="local-inference",
            data_dir=directory, database_path=directory / "review.db",
        )
        self.app = create_app(self.settings)
        self.orch = self.app.state.orchestrator
        self.driver = self.app.state.driver
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.admin = {"Authorization": "Bearer local-admin"}
        self.inference = {"Authorization": "Bearer local-inference", "X-Session-Id": "slot-a"}
        self.model = BASELINE_PROFILE.slug

    def test_parse_official_cli_output_and_unknown_balance(self):
        line = "[worker] endpoint-id | Hardware: L4 | Shape: Standard | Variant: GPU"
        self.assertEqual(parse_sessions_output(line), ["worker"])
        self.assertEqual(parse_usage_output("Current balance: -1.00 compute units\nUsage rate: 2.33/hr").balance_cu, -1)
        self.assertIsNone(parse_usage_output("Current balance: N/A\nUsage rate: 2.33/hr").balance_cu)
        self.assertIsNone(parse_usage_output("Usage rate: 2.33 CU/h").balance_cu)

    def test_distinct_roles_and_missing_real_key(self):
        self.assertEqual(self.client.get("/api/status", headers=self.inference).status_code, 401)
        self.assertEqual(self.client.get("/v1/models", headers=self.admin).status_code, 401)
        self.assertEqual(self.client.get("/v1/models", headers=self.inference).status_code, 200)
        self.app.state.settings = replace(self.settings, dry_run=False, inference_api_key="")
        self.assertEqual(self.client.get("/v1/models", headers=self.admin).status_code, 503)
        result = self.client.patch("/api/settings", headers=self.admin, json={"hf_token": "unused-fixture"})
        self.assertEqual(result.status_code, 422)

    def test_bootstrap_excludes_token_and_has_pinned_profile(self):
        script = build_worker_bootstrap_script(BASELINE_PROFILE, 8081, 45, hf_token="must-not-leak")
        compile(script, "worker", "exec")
        self.assertNotIn("must-not-leak", script)
        self.assertIn("b12644", script)
        self.assertIn(BASELINE_PROFILE.hf_revision, script)
        self.assertIn(WORKER_STARTED, script)

    def test_no_allocation_with_unconfirmed_balance(self):
        async def verify():
            self.orch.settings = replace(self.settings, dry_run=False)
            self.orch.state.usage_balance_cu = 100
            with patch.object(self.driver, "get_usage", return_value=UsageSnapshot()), patch.object(
                self.driver, "create_runtime", wraps=self.driver.create_runtime,
            ) as create:
                with self.assertRaises(BudgetCapExceededError):
                    await self.orch.ensure_ready(self.model)
                create.assert_not_called()
        asyncio.run(verify())

    def test_watchdog_retries_stop_and_confirms_absence(self):
        async def verify():
            await self.orch.ensure_ready(self.model)
            self.orch.state.last_activity_ts -= 4000
            watchdog = self.app.state.watchdog
            with patch.object(self.driver, "stop_runtime", wraps=self.driver.stop_runtime,
                              side_effect=[ColabDriverError("temporary"), DEFAULT]) as stop:
                with self.assertRaises(ColabDriverError):
                    await watchdog.run_once()
                self.assertEqual(self.orch.state.status, RuntimeStatus.DRAINING)
                self.assertIsNotNone(self.app.state.repo.get_managed_runtime(True))
                await watchdog.run_once()
                self.assertEqual(stop.await_count, 2)
            self.assertEqual(self.orch.state.status, RuntimeStatus.SLEEPING)
            self.assertIsNone(self.app.state.repo.get_managed_runtime(True))
        asyncio.run(verify())

    def test_idle_policy_preserves_active_slot_reservation(self):
        async def verify():
            await self.orch.ensure_ready(self.model)
            self.orch.acquire_or_validate_session_lock("slot-a")
            self.orch.state.last_activity_ts -= 4000
            await self.app.state.watchdog.run_once()
            self.assertEqual(self.orch.state.status, RuntimeStatus.READY)
            self.orch.release_session_lock()
            await self.app.state.watchdog.run_once()
            self.assertEqual(self.orch.state.status, RuntimeStatus.SLEEPING)
        asyncio.run(verify())

    def test_manual_stop_cancels_bootstrap_and_releases_assignment(self):
        async def verify():
            started = asyncio.Event()

            async def pending_bootstrap(*args, **kwargs):
                started.set()
                await asyncio.Event().wait()

            with patch.object(self.driver, "exec_python", side_effect=pending_bootstrap):
                self.orch.trigger_background_wake(self.model)
                await asyncio.wait_for(started.wait(), timeout=2)
                await asyncio.wait_for(self.orch.stop_runtime(), timeout=2)
            self.assertEqual(self.orch.state.status, RuntimeStatus.SLEEPING)
            self.assertEqual(await self.driver.list_assignments(), [])
            self.assertIsNone(self.app.state.repo.get_managed_runtime(True))
        asyncio.run(verify())

    def test_restart_releases_recorded_alias_even_if_config_changes(self):
        async def verify():
            await self.orch.ensure_ready(self.model)
            other_app = create_app(replace(self.settings, colab_session_name="new-alias"))
            restored = other_app.state.orchestrator
            restored.driver = self.driver
            await restored.reconcile_on_startup()
            self.assertEqual(restored.state.status, RuntimeStatus.SLEEPING)
            self.assertEqual(await self.driver.list_assignments(), [])
        asyncio.run(verify())

    def test_ambiguous_orphan_blocks_replacement(self):
        async def verify():
            repo = self.app.state.repo
            repo.save_managed_runtime(True, ManagedRuntime("lost-alias", previous_endpoints=("old",)))
            assignments = [SessionAssignment("?", "old"), SessionAssignment("?", "new")]
            with patch.object(self.driver, "list_assignments", return_value=assignments), patch.object(
                self.driver, "stop_runtime", wraps=self.driver.stop_runtime,
            ) as stop:
                with self.assertRaises(ColabDriverError):
                    await self.orch.stop_runtime()
                with self.assertRaises(ColabDriverError):
                    await self.orch.ensure_ready(self.model)
                stop.assert_not_called()
            self.assertIsNotNone(repo.get_managed_runtime(True))
        asyncio.run(verify())

    def test_same_model_cannot_transfer_slot_and_dead_tunnel_reconnects(self):
        async def verify():
            await self.orch.ensure_ready(self.model)
            self.orch.acquire_or_validate_session_lock("slot-a")
            denied = self.client.post("/v1/chat/completions",
                                      headers={**self.inference, "X-Session-Id": "slot-b"},
                                      json={"model": self.model})
            self.assertEqual(denied.status_code, 409)
            self.assertEqual(self.orch.state.locked_session_id, "slot-a")
            with patch.object(self.driver, "is_tunnel_alive", return_value=False), patch.object(
                self.driver, "start_ssh_tunnel", wraps=self.driver.start_ssh_tunnel,
            ) as connect:
                self.orch.trigger_background_wake(self.model)
                await self.orch._wake_task
                connect.assert_awaited_once()
            self.assertEqual(self.orch.state.status, RuntimeStatus.READY)
            self.assertEqual(self.orch.state.locked_session_id, "slot-a")
        asyncio.run(verify())

    def test_health_404_is_rejected(self):
        def factory(*args, **kwargs):
            return real_async_client(*args, transport=httpx.MockTransport(lambda request: httpx.Response(404)),
                                     **kwargs)
        with patch("colab_orchestrator.orchestrator.httpx.AsyncClient", side_effect=factory):
            with self.assertRaises(ColabDriverError):
                asyncio.run(self.orch._wait_for_upstream_health(timeout=0.02))

    def test_gateway_warms_then_streams_and_forwards_overload(self):
        self.orch.settings = replace(self.settings, dry_run=False)
        calls = []
        forwarded = []
        status = [200]

        def upstream(request):
            self.assertEqual(request.url.host, "127.0.0.1")
            if request.url.path == "/health":
                calls.append("health")
                return httpx.Response(200)
            request_body = json.loads(request.content)
            if not request_body.get("stream"):
                self.assertEqual(self.orch.state.status, RuntimeStatus.BOOTSTRAPPING)
                calls.append("warm")
                return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})
            calls.append("stream")
            forwarded.append(request_body["messages"])
            if status[0] == 503:
                return httpx.Response(503, headers={"Retry-After": "17"}, json={"error": "fixture"})
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  content=b'data: {"choices":[]}\n\ndata: [DONE]\n\n')

        def factory(*args, **kwargs):
            return real_async_client(*args, transport=httpx.MockTransport(upstream), **kwargs)

        with patch("httpx.AsyncClient", side_effect=factory), patch.object(
            self.driver, "exec_python", return_value=WORKER_STARTED,
        ), patch.object(self.driver, "create_runtime", wraps=self.driver.create_runtime) as create:
            headers = {**self.inference, "X-Cold-Start-Policy": "blocking_wake"}
            request = {"model": self.model, "messages": [{"role": "user", "content": "test"}], "stream": True}
            response = self.client.post("/v1/chat/completions", headers=headers, json=request)
            self.assertEqual(response.status_code, 200)
            self.assertIn("data: [DONE]", response.text)
            follow_up = [*request["messages"], {"role": "assistant", "content": "OK"},
                         {"role": "user", "content": "follow-up"}]
            response = self.client.post("/v1/chat/completions", headers=headers,
                                        json={**request, "messages": follow_up})
            self.assertEqual(response.status_code, 200)
            self.assertIn("data: [DONE]", response.text)
            self.assertEqual(forwarded, [request["messages"], follow_up])
            status[0] = 503
            overloaded = self.client.post("/v1/chat/completions", headers=headers, json=request)
            self.assertEqual(overloaded.status_code, 503)
            self.assertEqual(overloaded.headers["Retry-After"], "17")
            create.assert_awaited_once()
        self.assertEqual(calls, ["health", "warm", "stream", "stream", "stream"])
        self.assertEqual(self.orch.state.in_flight_requests, 0)
        asyncio.run(self.orch.shutdown())
        self.assertIsNone(self.app.state.repo.get_managed_runtime(False))
        self.assertEqual(asyncio.run(self.driver.list_assignments()), [])

    def test_profile_migration_preserves_existing_default_and_user_deletions(self):
        db = self.settings.database_path
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("DELETE FROM model_profiles WHERE slug = ?", (self.model,))
            conn.execute("UPDATE model_profiles SET is_default = 1 WHERE slug = 'gemma4-31b-heretic'")
            conn.execute("ALTER TABLE model_profiles DROP COLUMN hf_revision")
        migrated = Repository(db)
        self.assertEqual(migrated.get_default_profile().slug, "gemma4-31b-heretic")
        self.assertEqual(migrated.get_profile(self.model).context_length, 131072)
        self.assertTrue(migrated.delete_profile(self.model))
        self.assertIsNone(Repository(db).get_profile(self.model))


real_async_client = httpx.AsyncClient
