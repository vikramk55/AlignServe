"""Check that reports contain real source-specific observations and escape input."""

import json
import tempfile
import unittest
from pathlib import Path

from alignserve.reporting import render_report
from scripts.build_results import load_measurements

ROOT = Path(__file__).resolve().parents[1]


class ReportTests(unittest.TestCase):
    def test_reference_report(self):
        data = load_measurements(ROOT / "results")
        html = render_report(data, "results")
        for text in ("64.06%", "53.91%", "54.17%", "66.67%", "interval crosses zero"):
            self.assertIn(text, html)
        self.assertIn("Not measured in this source", html)
        self.assertIn("TTFT proxy", html)

    def test_no_fallback_and_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            data = json.loads((ROOT / "results/feedback_replay_metrics.json").read_text())
            (source / "feedback_learning_metrics.json").write_text(json.dumps(data))
            measured = load_measurements(source)
            self.assertEqual(list(measured), ["feedback"])
            html = render_report(measured, "<script>bad</script>")
            self.assertNotIn("<script>", html)
            self.assertIn("&lt;script&gt;", html)
            self.assertNotIn('href="#reward"', html)
            self.assertNotIn("64.06%", html)

    def test_missing_data(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            load_measurements(Path(tmp))
