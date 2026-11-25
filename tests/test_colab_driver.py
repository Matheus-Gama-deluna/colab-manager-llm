"""Unit tests for google-colab-cli output parsers."""

from __future__ import annotations

import unittest

from colab_orchestrator.colab_driver import parse_sessions_output, parse_usage_output


class TestColabDriverParsers(unittest.TestCase):
    def test_parse_usage_output(self) -> None:
        sample = """
        Subscription: Google AI Pro
        Compute units remaining: 142.5 CU
        Current burn rate: 1.85 CU/h
        """
        snap = parse_usage_output(sample)
        self.assertAlmostEqual(snap.balance_cu or 0.0, 142.5)
        self.assertAlmostEqual(snap.burn_rate_cu_per_hour or 0.0, 1.85)

    def test_parse_sessions_output(self) -> None:
        sample = """
        NAME                GPU   STATUS
        ---                 ---   ---
        colab-llm-worker    L4    running
        experiment-2        T4    running
        """
        sessions = parse_sessions_output(sample)
        self.assertEqual(sessions, ["colab-llm-worker", "experiment-2"])


if __name__ == "__main__":
    unittest.main()
