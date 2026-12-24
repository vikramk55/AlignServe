import tempfile
import unittest
from pathlib import Path

from alignserve.interaction import InteractionStore, group, grouped_split


class InteractionTests(unittest.TestCase):
    def test_consent_and_preference(self):
        with tempfile.TemporaryDirectory() as d:
            s = InteractionStore(Path(d) / "db.sqlite")
            self.assertFalse(s.record("x", "prompt", "a", "b", "blind_pair", False))
            self.assertFalse(s.record("y", "prompt", "same", "same", "retry_choice", True))
            self.assertTrue(
                s.record("z", "prompt", "original", "alternative", "retry_choice", True)
            )
            self.assertFalse(s.vote("z", "B", False))
            self.assertTrue(s.vote("z", "B", True))
            self.assertFalse(s.vote("z", "A", True))
            self.assertEqual(s.pairs(), [("prompt", "alternative", "original", "retry_choice")])
            self.assertEqual(s.stats()["usable_pairs"], 1)

    def test_groups(self):
        data = [(f"prompt {i}", "yes", "no", "blind_pair") for i in range(16)]
        data.append(("PROMPT 0", "a", "b", "retry_choice"))
        split = grouped_split(data)
        keys = [{group(x[0]) for x in s} for s in split]
        self.assertFalse(keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])
        self.assertEqual(sum(map(len, split)), 17)

    def test_insufficient_data(self):
        with self.assertRaises(ValueError):
            grouped_split([("p", "a", "b", "blind_pair")])


if __name__ == "__main__":
    unittest.main()
