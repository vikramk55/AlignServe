"""Policy branch correctness and accounting, without model downloads."""

import unittest
from unittest.mock import patch

from alignserve.inference import Reply
from alignserve.live_policy import respond


class PolicyTests(unittest.TestCase):
    @patch("alignserve.live_policy.score", return_value=[0.8])
    @patch("alignserve.live_policy.generate", return_value=Reply("135M", "A", 12, 0.4))
    def test_accepted_candidate_scored_once(self, generate, score):
        result = respond([object()], [object()], None, "Prompt", "reject", 0, 12, 0.5)
        self.assertEqual(result["generated_tokens"], 12)
        self.assertEqual(result["selected_index"], 0)
        generate.assert_called_once()
        score.assert_called_once()

    @patch("alignserve.live_policy.score", side_effect=[[0.2], [0.2, 0.7]])
    @patch(
        "alignserve.live_policy.generate",
        side_effect=[Reply("135M", "A", 12, 0.4), Reply("360M", "B", 9, 0.7)],
    )
    def test_escalation_selects_higher_reward_and_counts_all_tokens(self, generate, score):
        result = respond(
            [object(), object()], [object(), object()], None, "Prompt", "adaptive", 0, 12, 0.5
        )
        self.assertEqual(result["generated_tokens"], 21)
        self.assertEqual(result["selected"]["model"], "360M")
        self.assertEqual(result["selected_index"], 1)
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(score.call_count, 2)

    def test_missing_model_rejected(self):
        with self.assertRaises(ValueError):
            respond([object()], [object()], None, "Prompt", "adaptive", 0, 12, 0.5)
