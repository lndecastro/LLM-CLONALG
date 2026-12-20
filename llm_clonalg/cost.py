"""A priori estimate of the number of LLM queries, tokens, and cost.

Prices are USD per one million tokens (standard tier) as listed on
https://developers.openai.com/api/docs/pricing on 17 December 2026. Check
that page before a large run and pass ``prices`` to override.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from . import binpacking as bp
from .baselines import lmea_messages
from .llm import approx_tokens
from .operators import LLMHypermutation, mutation_intensity

PRICES_USD_PER_MTOK: Dict[str, Dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-6-luna": {"input": 0.10, "output": 0.50},
    "gpt-5.4-nano": {"input": 0.20, "output": 1.25},
    "gpt-5.6-luna": {"input": 0.20, "output": 1.20},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-5.4-mini": {"input": 0.75, "output": 4.50},
    # National Research Platform models: no per-token charge for eligible users.
    "gpt-oss": {"input": 0.0, "output": 0.0},
    "qwen3": {"input": 0.0, "output": 0.0},
    "qwen3-small": {"input": 0.0, "output": 0.0},
    "gemma": {"input": 0.0, "output": 0.0},
    "kimi": {"input": 0.0, "output": 0.0},
    "glm-5": {"input": 0.0, "output": 0.0},
}

TOKENS_PER_NUMBER = 4.5      # e.g. "-3.1416, " in JSON
TOKENS_PER_CODE_LINE = 12.0
CODE_LINES = 12


def _generations(max_evals, init, per_gen):
    return max(1, math.ceil((max_evals - init) / per_gen))


def estimate(cont=None, binp=None, model: str = "gpt-4o-mini",
             prices: Optional[Dict[str, Dict[str, float]]] = None, safety: float = 1.3):
    """Return a list of rows with queries, tokens, and cost per algorithm.

    ``safety`` inflates token counts to cover retries and verbose answers.
    """
    prices = prices or PRICES_USD_PER_MTOK
    if model not in prices:
        raise KeyError(f"No price for {model}; pass prices={{'{model}': {{'input': .., 'output': ..}}}}")
    pin, pout = prices[model]["input"], prices[model]["output"]
    rows = []
    rng = np.random.default_rng(0)

    if cont is not None:
        c = cont.clonalg
        per_gen = c.n_select * c.n_clones + c.n_replace
        for algo in cont.algorithms:
            if algo not in ("LMEA", "LLM-CLONALG", "LLM-CLONALG-fixed", "LLM-CLONALG-free"):
                continue
            q_total = tin = tout = 0
            for d in cont.dims:
                lo, hi = -5 * np.ones(d), 5 * np.ones(d)
                if algo == "LMEA":
                    gens = _generations(cont.max_evals, cont.lmea_pop, cont.lmea_offspring)
                    pop = [rng.uniform(lo, hi) for _ in range(cont.lmea_pop)]
                    msg = lmea_messages(pop, rng.random(cont.lmea_pop) * 100, cont.lmea_offspring,
                                        lo, hi, 10, 500, cont.max_evals)
                    out_tok = cont.lmea_offspring * (d * TOKENS_PER_NUMBER + 3) + 40
                else:
                    gens = _generations(cont.max_evals, c.pop_size, per_gen)
                    op = LLMHypermutation(llm=None, rho=cont.rho, r_max=cont.r_max, n_memory=c.n_memory)
                    parents = [rng.uniform(lo, hi) for _ in range(c.n_select)]
                    fp = list(rng.random(c.n_select) * 100)
                    ctx = {"lower": lo, "upper": hi, "generation": 10, "evals": 500,
                           "max_evals": cont.max_evals,
                           "memory": [(rng.uniform(lo, hi), 1.0)] * c.n_memory}
                    msg, _ = op.build_messages(parents, fp, mutation_intensity(np.linspace(1, 0, c.n_select), cont.rho), c.n_clones, ctx)
                    out_tok = c.n_select * c.n_clones * (d * TOKENS_PER_NUMBER + 3) + 20 * c.n_select
                in_tok = approx_tokens(msg[0]["content"] + msg[1]["content"]) + 10
                n = gens * cont.runs * len(cont.function_ids)
                q_total += n
                tin += n * in_tok
                tout += n * out_tok
            rows.append(_row("continuous", algo, q_total, tin * safety, tout * safety, pin, pout))

    if binp is not None:
        c = binp.clonalg
        code_tok = CODE_LINES * TOKENS_PER_CODE_LINE
        task_tok = approx_tokens(bp.TASK_DESCRIPTION)
        init_q = 1
        for algo in binp.algorithms:
            if algo == "LLM-CLONALG-code":
                per_gen = c.n_select * c.n_clones + c.n_replace
                gens = _generations(binp.max_evals, c.pop_size, per_gen)
                q = gens * 2 + init_q  # hypermutation + receptor editing
                tin = gens * (task_tok + (c.n_memory + c.n_select) * code_tok + 150) \
                    + gens * (task_tok + code_tok + 80) + task_tok + code_tok
                tout = gens * (c.n_select * c.n_clones * code_tok) + gens * c.n_replace * code_tok \
                    + (c.pop_size - 1) * code_tok
            elif algo == "LMEA-code":
                gens = _generations(binp.max_evals, binp.lmea_pop, binp.lmea_offspring)
                q = gens + init_q
                tin = gens * (task_tok + binp.lmea_pop * code_tok + 150) + task_tok + code_tok
                tout = gens * binp.lmea_offspring * code_tok + (binp.lmea_pop - 1) * code_tok
            else:
                continue
            rows.append(_row("binpacking", algo, q * binp.runs, tin * binp.runs * safety,
                             tout * binp.runs * safety, pin, pout))
    total = {"task": "TOTAL", "algorithm": model,
             "queries": sum(r["queries"] for r in rows),
             "input_Mtok": sum(r["input_Mtok"] for r in rows),
             "output_Mtok": sum(r["output_Mtok"] for r in rows),
             "cost_usd": sum(r["cost_usd"] for r in rows)}
    rows.append(total)
    return rows


def _row(task, algo, q, tin, tout, pin, pout):
    return {"task": task, "algorithm": algo, "queries": int(q),
            "input_Mtok": tin / 1e6, "output_Mtok": tout / 1e6,
            "cost_usd": tin / 1e6 * pin + tout / 1e6 * pout}
