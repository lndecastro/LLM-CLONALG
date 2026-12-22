"""OpenAIClient against a local OpenAI-compatible stub (no network, no key)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("openai")
from llm_clonalg.llm import PROVIDERS, OpenAIClient  # noqa: E402


class _Stub(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.seen.append(body)
        if "reasoning_effort" in body or "response_format" in body:  # server without these options
            bad = "reasoning_effort" if "reasoning_effort" in body else "response_format"
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": f"{bad} is not supported"}}).encode())
            return
        out = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
               "choices": [{"index": 0, "finish_reason": "stop",
                            "message": {"role": "assistant", "content": '{"ok": true}'}}],
               "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(out).encode())

    def log_message(self, *a):
        pass


def test_custom_base_url_and_json_mode_fallback(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("NRP_LLM_TOKEN", "test-token ")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    c = OpenAIClient(model="gpt-oss", base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                     key_env="NRP_LLM_TOKEN", max_retries=4, reasoning_effort="low")
    assert c.complete([{"role": "user", "content": "hi"}]) == '{"ok": true}'
    assert "response_format" in _Stub.seen[0] and "response_format" not in _Stub.seen[-1]
    assert "reasoning_effort" not in _Stub.seen[-1]
    assert c.usage.prompt_tokens == 5
    assert c.retries == 2 and "ok=1" in c.status()
    srv.shutdown()


def test_nrp_provider_entry():
    assert PROVIDERS["nrp"]["base_url"].startswith("https://")
    assert PROVIDERS["nrp"]["key_env"] == "NRP_LLM_TOKEN"


def test_nrp_long_timeout():
    assert PROVIDERS["nrp"]["timeout"] >= 300
