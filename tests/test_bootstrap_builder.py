"""Unit tests for llama-swap.yaml and Colab worker bootstrap script generation."""

from __future__ import annotations

import unittest

import yaml

from colab_orchestrator.bootstrap_builder import (
    build_llama_swap_yaml,
    build_worker_bootstrap_script,
)
from colab_orchestrator.db import DEFAULT_PROFILES, ModelProfile


class TestBootstrapBuilder(unittest.TestCase):
    def test_llama_swap_yaml_has_hermes_required_flags(self) -> None:
        rendered = build_llama_swap_yaml(DEFAULT_PROFILES, idle_unload_seconds=600)
        parsed = yaml.safe_load(rendered)
        self.assertIn("models", parsed)
        qwen = parsed["models"]["qwen3.8-27b-abliterated"]
        cmd = qwen["cmd"]
        self.assertIn("--jinja", cmd)
        self.assertIn("-c 65536", cmd)
        self.assertIn("-np 1", cmd)
        self.assertIn("-ctk q8_0", cmd)
        self.assertIn("-ctv q8_0", cmd)
        self.assertIn("${PORT}", cmd)
        self.assertEqual(qwen["ttl"], 600)

    def test_vllm_profile_generates_auto_tool_choice(self) -> None:
        vllm_profile = ModelProfile(
            slug="qwen3-vllm",
            display_name="Qwen3 vLLM",
            hf_repo="huihui-ai/Qwen3-32B-abliterated",
            hf_filename="config.json",
            engine="vllm",
            tool_call_parser="hermes",
            context_length=65536,
        )
        parsed = yaml.safe_load(build_llama_swap_yaml([vllm_profile]))
        cmd = parsed["models"]["qwen3-vllm"]["cmd"]
        self.assertIn("vllm serve", cmd)
        self.assertIn("--enable-auto-tool-choice", cmd)
        self.assertIn("--tool-call-parser hermes", cmd)

    def test_bootstrap_script_is_valid_python_and_uses_hf_xet_fallback(self) -> None:
        script = build_worker_bootstrap_script(
            target_profile=DEFAULT_PROFILES[0],
            remote_port=8081,
            max_nvme_gb=45,
            hf_token="hf_dummy",
        )
        compile(script, "bootstrap_worker.py", "exec")
        self.assertIn("huggingface_hub[hf_xet]", script)
        self.assertIn("HF_HUB_DISABLE_XET", script)
        self.assertIn("lru_cleanup", script)


if __name__ == "__main__":
    unittest.main()
