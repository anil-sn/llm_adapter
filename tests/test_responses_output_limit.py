"""Responses passthrough must enforce the configured output budget."""
import json
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from llm_adapter.gateway import server


class ResponsesOutputLimitTest(unittest.TestCase):
    def test_forwarded_limits(self):
        received = []

        async def upstream(**kwargs):
            received.append(json.loads(kwargs["content"]))
            return httpx.Response(200, json={"ok": True})

        limits = {"default_max_tokens": 16384, "max_output_tokens": 16384}
        with patch.dict(server.config, {"inference": limits}), \
             patch.object(server, "require_api_key", return_value="test-user"), \
             patch.object(server.client, "request", side_effect=upstream), \
             TestClient(server.app) as client:
            for requested, expected in [(None, 16384), (1000, 1000), (50000, 16384)]:
                with self.subTest(requested=requested):
                    body = {"model": "flash-next", "input": "hello"}
                    if requested is not None:
                        body["max_output_tokens"] = requested
                    response = client.post("/v1/responses", json=body)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(received[-1]["max_output_tokens"], expected)
                    self.assertEqual(received[-1]["input"], "hello")


if __name__ == "__main__":
    unittest.main()
