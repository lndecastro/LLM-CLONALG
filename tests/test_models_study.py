"""Multi-model study: strict client, profile, and report (offline)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from llm_clonalg import llm as L
from llm_clonalg import models_study as M
from llm_clonalg.experiment import make_configs, run_all, run_continuous


class _Down(L.LLMClient):
    def complete(self, messages, meta=None, temperature=None):
        raise L.LLMUnavailable("down")


def test_outage_abandons_the_run_instead_of_using_gaussian_clones(tmp_path):
    cfg, _ = make_configs("models", continuous=dict(function_ids=(1,), runs=1, max_evals=60))
    with pytest.raises(L.LLMUnavailable):
        run_continuous("LLM-CLONALG", 1, 10, 0, cfg, _Down())
    assert run_all(str(tmp_path), cfg, None, _Down(), workers=1, progress=False) == []


def test_study_shares_no_problem_or_seed_with_the_paper_and_is_paired():
    paper, _ = make_configs("paper")
    models, _ = make_configs("models")
    ctrl, _ = make_configs("models-controls")

    def seeds(c):
        return {c.seed + 1000 * r + 7 * f + d for r in range(c.runs) for f in c.function_ids for d in c.dims}
    assert models.instance != paper.instance and not seeds(models) & seeds(paper)
    assert (models.seed, models.instance, models.runs) == (ctrl.seed, ctrl.instance, ctrl.runs)
    a = run_continuous("LLM-CLONALG", 1, 10, 0, models, L.MockLLM())
    b = run_continuous("RANDOM-BUDGET", 1, 10, 0, ctrl, None)
    assert a["curve"][0] == b["curve"][0]
    assert 0 < a["stats"]["clones_improving"] < a["stats"]["clones_evaluated"]


def test_a12():
    assert M.a12([1, 2], [3, 4]) == 1.0 and M.a12([1, 1], [1, 1]) == 0.5


def test_strict_client_settings_retry_and_log(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    seen = []

    class Stub(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            code = 404 if body["model"] == "gone" else 429 if len(seen) < 5 else 200
            out = {"error": {"message": "no"}} if code != 200 else {
                "id": "x", "object": "chat.completion", "created": 0, "model": "real/checkpoint",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "{}"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}}
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    log = tmp_path / "calls.jsonl"

    def client(model):
        return L.OpenAIClient(model=model, api_key="k", max_retries=1, strict=True, call_log=str(log),
                              base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                              extra_body=L.NRP_MODELS["deepseek"]["extra_body"])
    # more rate-limit errors than max_retries: a strict client keeps waiting
    assert client("deepseek").complete([{"role": "user", "content": "hi"}], {"call_key": "cont/x"}) == "{}"
    assert seen[-1]["chat_template_kwargs"] == {"reasoning_effort": "low"}
    rec = json.loads(log.read_text())
    assert rec["served_model"] == "real/checkpoint" and rec["call_key"] == "cont/x"
    with pytest.raises(L.LLMUnavailable):  # an unknown model fails at once
        client("gone").complete([{"role": "user", "content": "hi"}])
    srv.shutdown()


def test_report_from_mock_runs(tmp_path):
    small = dict(runs=30, max_evals=60)
    for i, m in enumerate(("gpt-oss", "qwen", "gemma")):
        cfg, _ = make_configs("models", continuous=small)
        run_all(str(tmp_path / "r" / m), cfg, None, L.MockLLM(seed=i), workers=4, progress=False)
    cfg, _ = make_configs("models-controls", continuous=small)
    run_all(str(tmp_path / "c"), cfg, None, None, workers=4, progress=False)
    M.write_report(str(tmp_path / "r"), str(tmp_path / "c"), str(tmp_path / "out"))
    r = M.analyze(str(tmp_path / "r"), str(tmp_path / "c"))
    assert len(r["versus"]) == 4 * 3 * 2 and len(r["pairs"]) == 4 * 3
    assert np.isfinite(r["behavior"]["improving"]).all()
    assert (tmp_path / "out" / "errors.tex").exists()
    # an unfinished model must stop the report, not shrink the tests
    p = tmp_path / "r" / "qwen" / "runs.jsonl"
    p.write_text("\n".join(p.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="29 of 30"):
        M.analyze(str(tmp_path / "r"), str(tmp_path / "c"))
