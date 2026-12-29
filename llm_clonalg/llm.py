"""LLM clients used by the variation operators.

Three clients share one interface, ``complete(messages, meta) -> str``:

* :class:`OpenAIClient` calls the OpenAI Chat Completions API. The key is
  read from the ``OPENAI_API_KEY`` environment variable (in Colab, entered
  with ``getpass`` or stored as a Colab secret). No key is ever written to
  disk by this package.
* :class:`MockLLM` is an offline stand-in used for tests and dry runs. It
  does NOT emulate a language model; it returns random proposals with the
  requested JSON structure so that the pipeline can be checked end to end
  without cost. Results obtained with it must never be reported as LLM
  results.
* :class:`CachedClient` wraps any client and stores every response in a
  JSON-lines file, so interrupted experiments can resume and reruns are
  reproducible at zero cost.

All clients keep a thread-safe :class:`Usage` record of calls and tokens.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

Messages = List[Dict[str, str]]


@dataclass
class Usage:
    calls: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, prompt: int, completion: int, cached: bool = False, failed: bool = False):
        with self._lock:
            self.calls += 1
            self.prompt_tokens += int(prompt)
            self.completion_tokens += int(completion)
            self.cached_calls += int(cached)
            self.failures += int(failed)

    def as_dict(self) -> Dict[str, int]:
        return {
            "calls": self.calls,
            "failures": self.failures,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_calls": self.cached_calls,
        }


def approx_tokens(text: str) -> int:
    """Rough token count (about four characters per token for English/JSON)."""
    return max(1, len(text) // 4)


def extract_json(text: str) -> Any:
    """Parse the first JSON object or array found in ``text``."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start = text.find(open_c)
        end = text.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("No JSON found in LLM response")


class LLMUnavailable(RuntimeError):
    """The endpoint gave no answer (outage, rate limit, rejected request).

    Raised only by a ``strict`` client. The operators do not replace such a query by
    Gaussian clones: the run is abandoned and repeated later, so an outage of a shared
    service is never counted as a failure of the model.
    """


class LLMClient:
    """Base interface."""

    model: str = "base"

    def __init__(self):
        self.usage = Usage()

    def complete(self, messages: Messages, meta: Optional[Dict[str, Any]] = None,
                 temperature: Optional[float] = None) -> str:
        raise NotImplementedError


#: OpenAI-compatible endpoints known to work with this client.
PROVIDERS = {
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY", "model": "gpt-4o-mini"},
    # National Research Platform (nrp.ai), LiteLLM proxy; token from nrp.ai/llmtoken.
    # gpt-oss reasons before answering; "low" effort and a long timeout keep calls from
    # timing out on a busy shared endpoint.
    "nrp": {"base_url": "https://ellm.nrp-nautilus.io/v1", "key_env": "NRP_LLM_TOKEN",
            "model": "gpt-oss", "timeout": 600.0, "reasoning_effort": "low"},
}

#: Models of the multi-model study (names served by NRP; checkpoints from its models page,
#: read on Dec 29, 2026). Each model runs at its lowest documented reasoning effort; gemma
#: has no effort levels, only thinking on (the default) or off, so it keeps the default.
NRP_MODELS = {
    "gpt-oss": {"checkpoint": "openai/gpt-oss-120b", "reasoning_effort": "low"},
    "qwen": {"checkpoint": "Qwen/Qwen3.8-Flash-Next-FP8", "reasoning_effort": "low"},
    "gemma": {"checkpoint": "google/gemma-4-31B-it-qat-w4a16-ct", "reasoning_effort": None},
    "deepseek": {"checkpoint": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "reasoning_effort": None,
                 "extra_body": {"chat_template_kwargs": {"reasoning_effort": "low"}}},
}


class OpenAIClient(LLMClient):
    """Chat Completions client with retries and JSON mode.

    Works with the OpenAI API and with any OpenAI-compatible endpoint
    (``base_url``), such as the National Research Platform LLM service.
    """

    def __init__(self, model: str = "gpt-4o-mini", temperature: Optional[float] = 1.0,
                 max_tokens: Optional[int] = 4096, json_mode: bool = True,
                 max_retries: int = 6, timeout: float = 120.0, api_key: Optional[str] = None,
                 reasoning_effort: Optional[str] = None, base_url: Optional[str] = None,
                 key_env: str = "OPENAI_API_KEY", extra_body: Optional[Dict[str, Any]] = None,
                 strict: bool = False, give_up_s: float = 3 * 3600.0,
                 call_log: Optional[str] = None):
        super().__init__()
        from openai import OpenAI  # imported lazily so tests run without the SDK

        key = api_key or os.environ.get(key_env)
        if not key:
            raise RuntimeError(
                f"{key_env} is not set. In Colab, run the key cell of the notebook."
            )
        self._client = OpenAI(api_key=key.strip(), timeout=timeout, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        self.max_retries = max_retries
        self.reasoning_effort = reasoning_effort
        self.extra_body = extra_body
        self.strict = strict      # wait for the service, then raise LLMUnavailable (see there)
        self.give_up_s = give_up_s
        self.call_log = call_log  # JSON-lines file with one record per answered query
        self._log_lock = threading.Lock()
        self.retries = 0          # failed attempts that were retried (timeouts, rate limits, ...)
        self.last_error = ""      # last error message, for progress displays
        self.latencies: List[float] = []  # seconds per successful call

    def status(self) -> str:
        """One-line summary for progress bars."""
        u = self.usage
        lat = self.latencies[-50:]
        avg = f"{sum(lat) / len(lat):.0f}s" if lat else "-"
        msg = f"{self.model}: llm ok={u.calls - u.failures} failed={u.failures} retries={self.retries} avg={avg}"
        if self.last_error:
            msg += f" last_error={self.last_error[:60]}"
        return msg

    def complete(self, messages, meta=None, temperature=None):
        kwargs: Dict[str, Any] = {"model": self.model, "messages": messages}
        temp = self.temperature if temperature is None else temperature
        if temp is not None:
            kwargs["temperature"] = float(temp)
        if self.max_tokens:
            kwargs["max_completion_tokens"] = int(self.max_tokens)
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        delay = 2.0
        last_err: Optional[Exception] = None
        start = time.time()
        attempts = rejected = 0
        dropped: List[str] = []   # options the endpoint refused, kept in the call log
        while True:
            if self.strict:
                if rejected >= self.max_retries or time.time() - start > self.give_up_s:
                    break
            elif attempts >= self.max_retries:
                break
            attempts += 1
            try:
                t0 = time.time()
                resp = self._client.chat.completions.create(**kwargs)
                seconds = time.time() - t0
                self.latencies.append(seconds)
                text = resp.choices[0].message.content or ""
                u = getattr(resp, "usage", None)
                self._log_call(meta, resp, u, seconds, attempts, dropped)
                self.usage.add(getattr(u, "prompt_tokens", 0) or 0,
                               getattr(u, "completion_tokens", 0) or 0)
                return text
            except Exception as err:  # network, rate limit, server errors
                last_err = err
                msg = str(err).lower()
                self.retries += 1
                self.last_error = f"{type(err).__name__}: {err}".replace("\n", " ")
                if "reasoning_effort" in msg and "reasoning_effort" in kwargs:
                    dropped.append("reasoning_effort")
                    kwargs.pop("reasoning_effort")  # endpoint or model without this option
                    continue
                if "temperature" in msg and "temperature" in kwargs:
                    dropped.append("temperature")
                    kwargs.pop("temperature")  # some reasoning models reject it
                    continue
                if "response_format" in msg and "response_format" in kwargs:
                    dropped.append("response_format")
                    kwargs.pop("response_format")  # endpoint without JSON mode; prompts still ask for JSON
                    continue
                if "max_completion_tokens" in msg and "max_completion_tokens" in kwargs:
                    kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")  # older servers
                    continue
                if getattr(err, "status_code", None) in (400, 401, 403, 404, 422):
                    rejected += 1  # waiting does not help, unlike with 429 or 5xx
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60.0)
        self.usage.add(0, 0, failed=True)
        if self.strict:
            raise LLMUnavailable(f"{self.model}: no answer: {last_err}")
        raise RuntimeError(f"OpenAI call failed after retries: {last_err}")


    def _log_call(self, meta, resp, usage, seconds, attempts, dropped):
        if not self.call_log:
            return
        details = getattr(usage, "completion_tokens_details", None)
        rec = {"call_key": (meta or {}).get("call_key"), "model": self.model,
               "served_model": getattr(resp, "model", None),
               "finish_reason": resp.choices[0].finish_reason,
               "prompt_tokens": getattr(usage, "prompt_tokens", None),
               "completion_tokens": getattr(usage, "completion_tokens", None),
               "reasoning_tokens": getattr(details, "reasoning_tokens", None),
               "seconds": round(seconds, 2), "attempts": attempts, "dropped": list(dropped),
               "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with self._log_lock, open(self.call_log, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


class MockLLM(LLMClient):
    """Offline, zero-cost stand-in (NOT a language model).

    It reads the structured ``meta`` dictionary that every operator passes
    along with its prompt and answers in the expected JSON format. A small
    fraction of its continuous proposals deliberately violate the edit
    budget so that the budget-enforcement code is exercised.
    """

    model = "mock"

    def __init__(self, seed: int = 0, violation_rate: float = 0.2, failure_rate: float = 0.02):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.violation_rate = violation_rate
        self.failure_rate = failure_rate
        self._lock = threading.Lock()

    def complete(self, messages, meta=None, temperature=None):
        meta = meta or {}
        prompt_text = " ".join(m["content"] for m in messages)
        with self._lock:
            out = self._answer(meta)
        self.usage.add(approx_tokens(prompt_text), approx_tokens(out))
        return out

    def _answer(self, meta):
        rng = self.rng
        if rng.random() < self.failure_rate:
            return "Sorry, I cannot help with that."  # exercises fallbacks
        kind = meta.get("kind")
        if kind == "hypermutation":
            res = {}
            for p in meta["parents"]:
                x = np.asarray(p["x"])
                r = np.asarray(p["radius"])
                lo, hi = np.asarray(meta["lower"]), np.asarray(meta["upper"])
                clones = []
                for _ in range(meta["n_clones"]):
                    scale = 3.0 if rng.random() < self.violation_rate else 0.8
                    k = len(x) if rng.random() < self.violation_rate else p["k"]
                    idx = rng.choice(len(x), size=k, replace=False)
                    c = x.copy()
                    c[idx] += rng.uniform(-1, 1, k) * r[idx] * scale
                    clones.append(np.round(np.clip(c, lo, hi), 4).tolist())
                res[str(p["id"])] = clones
            return json.dumps({"clones": res})
        if kind == "lmea":
            pop = meta["population"]
            lo, hi = np.asarray(meta["lower"]), np.asarray(meta["upper"])
            kids = []
            for _ in range(meta["n_offspring"]):
                a, b = rng.choice(len(pop), 2, replace=False)
                xa, xb = np.asarray(pop[a]), np.asarray(pop[b])
                w = rng.random(len(xa))
                c = w * xa + (1 - w) * xb + rng.normal(0, 0.1, len(xa)) * (hi - lo) * 0.05
                kids.append(np.round(np.clip(c, lo, hi), 4).tolist())
            return json.dumps({"selected_parents": [0, 1], "offspring": kids})
        if kind == "code_hypermutation":
            res = {}
            for p in meta["parents"]:
                code = p["code"]
                clones = []
                for _ in range(meta["n_clones"]):
                    coef = round(float(rng.uniform(0.0, 2.0)), 3)
                    clones.append(_mock_code_edit(code, coef))
                res[str(p["id"])] = clones
            return json.dumps({"clones": res})
        if kind == "code_lmea":
            kids = []
            for _ in range(meta["n_offspring"]):
                code = meta["population"][int(rng.integers(len(meta["population"])))]
                kids.append(_mock_code_edit(code, round(float(rng.uniform(0, 2)), 3)))
            return json.dumps({"selected_parents": [0], "offspring": kids})
        if kind == "code_init":
            kids = [_mock_code_edit(meta["seed_code"], round(float(rng.uniform(0, 2)), 3))
                    for _ in range(meta["n"])]
            return json.dumps({"heuristics": kids})
        return json.dumps({})


def _mock_code_edit(code: str, coef: float) -> str:
    """Replace (or add) a tunable tie-breaking term in a priority function."""
    lines = [ln for ln in code.rstrip().splitlines() if "# mock-term" not in ln]
    lines = [ln.replace("base = ", "return ", 1) if ln.strip().startswith("base = ") else ln
             for ln in lines]
    ret_idx = max(i for i, ln in enumerate(lines) if ln.strip().startswith("return"))
    indent = lines[ret_idx][: len(lines[ret_idx]) - len(lines[ret_idx].lstrip())]
    expr = lines[ret_idx].strip()[len("return"):].strip()
    lines[ret_idx] = f"{indent}base = {expr}"
    lines.insert(ret_idx + 1, f"{indent}return base - {coef} * (bins - item) ** 2 / bins.max()  # mock-term")
    return "\n".join(lines) + "\n"


class CachedClient(LLMClient):
    """Disk cache keyed by (model, messages, temperature, call key).

    ``self.usage`` counts cache hits only; billed calls and tokens are in
    ``self.inner.usage``.
    """

    def __init__(self, inner: LLMClient, path: str):
        super().__init__()
        self.inner = inner
        self.model = inner.model
        self.path = path
        self._lock = threading.Lock()
        self._cache: Dict[str, str] = {}
        if os.path.exists(path):
            with open(path) as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                        self._cache[rec["k"]] = rec["v"]
                    except Exception:
                        continue
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def _key(self, messages, meta, temperature) -> str:
        payload = json.dumps(
            {"m": self.model, "msg": messages, "t": temperature,
             "c": (meta or {}).get("call_key")},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def status(self) -> str:
        inner = getattr(self.inner, "status", None)
        return (inner() + " " if inner else "") + f"cached={self.usage.cached_calls}"

    def complete(self, messages, meta=None, temperature=None):
        k = self._key(messages, meta, temperature)
        with self._lock:
            hit = self._cache.get(k)
        prompt_text = " ".join(m["content"] for m in messages)
        if hit is not None:
            self.usage.add(approx_tokens(prompt_text), approx_tokens(hit), cached=True)
            return hit
        out = self.inner.complete(messages, meta, temperature)  # billed tokens: inner.usage
        with self._lock:
            self._cache[k] = out
            with open(self.path, "a") as fh:
                fh.write(json.dumps({"k": k, "v": out}) + "\n")
        return out
