"""HTTP contract and local-only security regression tests."""

import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from alignserve.workbench import create_app


class WorkbenchHTTPTests(unittest.TestCase):
    def setUp(self):
        self.service = Mock()
        self.service.status.return_value = {
            "profile": "small",
            "models": ["135M"],
            "candidate_available": False,
            "usable_pairs": 0,
            "unique_prompt_groups": 0,
            "consented_comparisons": 0,
            "votes": 0,
            "source_counts": {},
        }
        self.service.turn.return_value = {"mode": "chat", "selected": {}}
        self.context = TestClient(create_app(lambda: self.service), base_url="http://127.0.0.1")
        self.client = self.context.__enter__()
        self.addCleanup(self.context.__exit__, None, None, None)

    def test_status_and_asset_routes(self):
        self.assertEqual(self.client.get("/status").json(), self.service.status.return_value)
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("Research workbench", home.text)
        self.assertIn("/assets/workbench.js", home.text)
        self.assertEqual(self.client.get("/assets/workbench.js").status_code, 200)
        self.assertEqual(self.client.get("/research").status_code, 200)
        self.assertEqual(home.headers["x-content-type-options"], "nosniff")
        self.assertIn("script-src 'self'", home.headers["content-security-policy"])

    def test_host_and_origin_denied(self):
        self.assertEqual(self.client.get("/status", headers={"Host": "evil.test"}).status_code, 400)
        response = self.client.post(
            "/turn", json={"message": "hello"}, headers={"Origin": "https://evil.test"}
        )
        self.assertEqual(response.status_code, 403)
        self.service.turn.assert_not_called()

    def test_request_validation_prevents_model_work(self):
        for data in [
            {"message": ""},
            {"message": "hello", "max_tokens": 500},
            {"message": "hello", "strategy": "unknown"},
            {"message": "hello", "threshold": 11},
            {"message": "hello", "extra_field": "not accepted"},
        ]:
            self.assertEqual(self.client.post("/turn", json=data).status_code, 422)
        self.service.turn.assert_not_called()

    def test_valid_requests_delegate_to_injected_service(self):
        self.assertEqual(self.client.post("/turn", json={"message": "hello"}).status_code, 200)
        self.service.turn.assert_called_once()
        request = self.service.turn.call_args.args[0]
        self.assertEqual(request.message, "hello")

    def test_expected_failure_does_not_expose_input(self):
        from alignserve.workbench_service import WorkbenchError

        self.service.turn.side_effect = WorkbenchError(409, "Train a candidate reward head first.")
        response = self.client.post("/turn", json={"message": "private test"})
        self.assertEqual(response.status_code, 409)
        self.assertNotIn("private test", response.text)


if __name__ == "__main__":
    unittest.main()
