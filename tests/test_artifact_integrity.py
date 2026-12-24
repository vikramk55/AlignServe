"""Reference checkpoint verification before deserialization."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from alignserve.integrity import verify_artifacts


class ArtifactTests(unittest.TestCase):
    def test_reference_manifest(self):
        root = Path(__file__).resolve().parents[1] / "artifacts"
        verify_artifacts(root)

    def test_changed_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "reward_head.pt").write_bytes(b"changed")
            digest = hashlib.sha256(b"expected").hexdigest()
            (root / "manifest.json").write_text(
                json.dumps({"sha256": {"reward_head.pt": digest}}), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                verify_artifacts(root)
