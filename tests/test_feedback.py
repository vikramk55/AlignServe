import json
import tempfile
import unittest
from pathlib import Path

from alignserve.feedback import FeedbackStore, arm


class TestFeedback(unittest.TestCase):
    def test_stable_assignment(self):
        self.assertEqual(arm("session-A"), arm("session-A"))
        self.assertIn(arm("session-B"), ("small", "blend"))

    def test_consent_vote_and_export(self):
        with tempfile.TemporaryDirectory() as d:
            store = FeedbackStore(Path(d) / "test.db")
            self.assertFalse(store.record("1", "Human: hi", "hello", "bye", "small", False))
            self.assertFalse(store.vote("1", "A", True))
            self.assertTrue(store.record("2", "Human: hi", "hello", "bye", "blend", True))
            self.assertFalse(store.vote("2", "A", False))
            self.assertTrue(store.vote("2", "B", True))
            self.assertFalse(store.vote("2", "A", True))
            path = Path(d) / "pairs.jsonl"
            store.export_pairs(path)
            row = json.loads(path.read_text())
            self.assertTrue(row["chosen"].endswith("bye"))
            self.assertTrue(row["rejected"].endswith("hello"))


if __name__ == "__main__":
    unittest.main()
