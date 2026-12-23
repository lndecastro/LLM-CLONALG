"""Heuristic search task: online bin packing.

Items arrive one at a time and must be placed immediately. A heuristic is a
Python function ``priority(item, bins) -> np.ndarray`` that scores every bin
that can still receive the item (``bins`` holds their remaining
capacities); the item goes to the bin with the highest score. This is the
formulation used by FunSearch (Romera-Paredes et al., 2024) and EoH (Liu et
al., 2024). Instances are drawn from the Weibull distribution of
Castineiras et al. (2012): shape 3, scale 45, capacity 100, integer sizes
clipped to [1, 100].

Fitness (to be minimized) is the mean excess number of bins, in percent,
relative to the L1 lower bound ceil(sum(sizes) / capacity).

Two representations are supported:

* program (LLM-CLONALG and LMEA): the source code of ``priority``;
* parametric (classical CLONALG and GA): a weight vector w in [-1, 1]^6 of
  a linear priority over six hand-crafted features. w = e_1 is best fit.
"""
from __future__ import annotations

import ast
import builtins
import concurrent.futures as cf
import difflib
import math
import multiprocessing as mp
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .llm import LLMClient, approx_tokens, extract_json
from .operators import OperatorStats, mutation_intensity

CAPACITY = 100

# ---------------------------------------------------------------------------
# Instances and evaluation
# ---------------------------------------------------------------------------

def weibull_instances(n_instances: int, n_items: int, seed: int, shape: float = 3.0,
                      scale: float = 45.0, capacity: int = CAPACITY) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_instances):
        s = np.round(scale * rng.weibull(shape, n_items))
        out.append(np.clip(s, 1, capacity).astype(float))
    return out


def l1_bound(items: np.ndarray, capacity: int = CAPACITY) -> int:
    return int(math.ceil(items.sum() / capacity))


def pack(priority, items: np.ndarray, capacity: int = CAPACITY) -> int:
    """Online packing with a priority function; returns the number of bins used."""
    bins = np.full(len(items), float(capacity))
    for item in items:
        valid = np.flatnonzero(bins - item >= 0)
        scores = np.asarray(priority(float(item), bins[valid].copy()), dtype=float).reshape(-1)
        if scores.size != valid.size or not np.all(np.isfinite(scores)):
            raise ValueError("priority must return one finite score per feasible bin")
        bins[valid[int(np.argmax(scores))]] -= item
    return int(np.count_nonzero(bins != capacity))


def excess_percent(priority, instances: Sequence[np.ndarray], capacity: int = CAPACITY) -> float:
    ex = []
    for items in instances:
        lb = l1_bound(items, capacity)
        ex.append(100.0 * (pack(priority, items, capacity) - lb) / lb)
    return float(np.mean(ex))


# ---------------------------------------------------------------------------
# Seed heuristics and the parametric family
# ---------------------------------------------------------------------------
BEST_FIT = '''def priority(item, bins):
    """Best fit: prefer the bin that leaves the least free space."""
    return -(bins - item)
'''

FIRST_FIT = '''def priority(item, bins):
    """First fit: prefer the earliest opened bin."""
    return -np.arange(len(bins), dtype=float)
'''

WORST_FIT = '''def priority(item, bins):
    """Worst fit: prefer the bin that leaves the most free space."""
    return bins - item
'''

SEED_HEURISTICS = [BEST_FIT, FIRST_FIT, WORST_FIT]
N_FEATURES = 6


def features(item: float, bins: np.ndarray, capacity: int = CAPACITY) -> np.ndarray:
    r = bins - item
    return np.stack([
        -r / capacity,                       # best fit
        (r / capacity) ** 2,                 # quadratic slack
        bins / capacity,                     # current free space
        item / bins,                         # item-to-space ratio
        np.exp(-10.0 * r / capacity),        # near-perfect fit bonus
        (bins < capacity).astype(float),     # bin already opened
    ])


def param_priority(w: np.ndarray, capacity: int = CAPACITY):
    w = np.asarray(w, dtype=float)

    def priority(item, bins):
        return w @ features(item, bins, capacity)
    return priority


# ---------------------------------------------------------------------------
# Sandboxed evaluation of LLM-written programs
# ---------------------------------------------------------------------------
_ALLOWED_MODULES = {"numpy", "math"}
_SAFE_BUILTINS = {k: getattr(builtins, k) for k in (
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max",
    "min", "pow", "range", "reversed", "round", "set", "sorted", "sum", "tuple", "zip",
    "isinstance", "ValueError", "ZeroDivisionError", "Exception", "True", "False", "None")
    if hasattr(builtins, k)}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in _ALLOWED_MODULES:
        raise ImportError(f"import of {name} is not allowed")
    return __import__(name, globals, locals, fromlist, level)


def compile_priority(code: str):
    """Compile ``code`` and return its ``priority`` function (raises on error)."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("dunder attribute access is not allowed")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise ValueError("global statements are not allowed")
    env = {"__builtins__": dict(_SAFE_BUILTINS, __import__=_safe_import), "np": np, "math": math}
    exec(compile(tree, "<heuristic>", "exec"), env)
    fn = env.get("priority")
    if not callable(fn):
        raise ValueError("code does not define priority(item, bins)")
    return fn


def _evaluate_code_worker(code: str, instances: List[np.ndarray]) -> float:
    try:
        with np.errstate(all="ignore"):
            return excess_percent(compile_priority(code), instances)
    except Exception:
        return float("inf")


class CodeEvaluator:
    """Evaluate programs in worker processes with a wall-clock timeout."""

    def __init__(self, instances: List[np.ndarray], timeout: float = 30.0, workers: int = 2):
        self.instances = instances
        self.timeout = timeout
        self.workers = workers
        self._lock = threading.Lock()
        self._pool = self._new_pool()
        self.timeouts = 0

    def _new_pool(self):
        return cf.ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context("spawn"))

    def __call__(self, code: str) -> float:
        with self._lock:
            pool = self._pool
        fut = pool.submit(_evaluate_code_worker, code, self.instances)
        try:
            return float(fut.result(timeout=self.timeout))
        except cf.TimeoutError:
            self.timeouts += 1
            with self._lock:
                if self._pool is pool:
                    for p in getattr(pool, "_processes", {}).values():
                        p.terminate()
                    pool.shutdown(wait=False, cancel_futures=True)
                    self._pool = self._new_pool()
            return float("inf")
        except Exception:
            return float("inf")

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)


def normalize_code(code: str) -> str:
    """Canonical form of a program: no comments, no docstrings, standard layout.

    Rewording a docstring or adding a comment does not change the heuristic, so
    the edit budget counts only changed statements. Unparsable code is returned
    unchanged (it fails later, at evaluation).
    """
    try:
        tree = ast.parse(code.strip())
    except SyntaxError:
        return code.strip()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (isinstance(body, list) and body and isinstance(body[0], ast.Expr)
                and isinstance(getattr(body[0], "value", None), ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def changed_lines(a: str, b: str) -> int:
    """Number of statement lines changed between two programs (insertions, deletions,
    replacements), ignoring comments, docstrings, and formatting."""
    al = [ln.rstrip() for ln in normalize_code(a).splitlines()]
    bl = [ln.rstrip() for ln in normalize_code(b).splitlines()]
    n = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=al, b=bl).get_opcodes():
        if tag != "equal":
            n += max(i2 - i1, j2 - j1)
    return n


# ---------------------------------------------------------------------------
# Prompts for program antibodies
# ---------------------------------------------------------------------------
TASK_DESCRIPTION = (
    "Task: online bin packing. Items with integer sizes in [1, 100] arrive one at a time and "
    "must be placed immediately into bins of capacity 100. A heuristic is a Python function\n"
    "    def priority(item: float, bins: np.ndarray) -> np.ndarray\n"
    "that receives the size of the current item and the remaining capacities of all bins that "
    "can still receive it (unused bins have remaining capacity 100), and returns one score per "
    "bin. The item is placed in the bin with the highest score. Item sizes follow a Weibull "
    "distribution. The fitness of a heuristic is the mean excess number of bins, in percent, "
    "over the lower bound ceil(sum of sizes / 100); lower is better. Code rules: use only "
    "numpy (as np) and math, no other imports, no I/O, return a 1-D array with one finite "
    "score per bin, and keep the function vectorized and fast."
)

SYSTEM_CODE_HM = (
    "You are the hypermutation operator of a clonal selection algorithm (CLONALG) that evolves "
    "heuristics written as Python programs. You receive programs (antibodies) with their "
    "fitness and propose edited copies (clones). Reply with a single JSON object and nothing else."
)


def _code_block(code: str) -> str:
    return "```python\n" + code.strip() + "\n```"


class CodeLLMHypermutation:
    """LLM hypermutation for program antibodies.

    The edit budget is the maximum number of changed lines,
    ``max(1, ceil(alpha * max_lines))`` with alpha = exp(-rho * f_norm).
    A program cannot be projected onto the budget, so clones that exceed it
    are discarded (``enforce_budget=True``) and replaced by the parent's
    best compliant proposals only; the count is logged.
    """

    name = "llm_code"

    def __init__(self, llm: LLMClient, rho: float = 3.0, max_lines: int = 12, n_memory: int = 2,
                 batch_parents: bool = True, affinity_budget: bool = True,
                 enforce_budget: bool = True, fixed_alpha: float = 0.5):
        self.llm = llm
        self.rho = rho
        self.max_lines = max_lines
        self.n_memory = n_memory
        self.batch_parents = batch_parents
        self.affinity_budget = affinity_budget
        self.enforce_budget = enforce_budget
        self.fixed_alpha = fixed_alpha
        self.stats = OperatorStats()

    def reset(self):
        self.stats = OperatorStats()

    def budget(self, alpha: float) -> int:
        return max(1, int(math.ceil(alpha * self.max_lines)))

    def build_messages(self, parents, f_parents, alpha, n_clones, ctx):
        lines = [TASK_DESCRIPTION, "", "Memory (best heuristics found so far):"]
        for j, (code, f) in enumerate(ctx.get("memory", [])[: self.n_memory]):
            lines += [f"Memory {j + 1}: fitness {f:.4f}", _code_block(code)]
        lines += ["", "Antibodies to hypermutate. Each has an edit budget, inversely proportional "
                  "to its affinity: good programs get small edits, poor programs get large edits."]
        meta_parents = []
        for i, (code, f, a) in enumerate(zip(parents, f_parents, alpha)):
            k = self.budget(a)
            lines += [f"Antibody {i}: fitness {f:.4f}; budget: change at most {k} lines.",
                      _code_block(code)]
            meta_parents.append({"id": i, "code": code, "k": k})
        lines += ["", f"For each antibody, return {n_clones} distinct edited versions that respect "
                  "its budget and that you expect to have lower fitness (fewer bins). Each version "
                  "must be a complete definition of priority(item, bins).",
                  'Answer format: {"clones": {"0": ["<code>", ...], "1": [...], ...}}']
        messages = [{"role": "system", "content": SYSTEM_CODE_HM},
                    {"role": "user", "content": "\n".join(lines)}]
        meta = {"kind": "code_hypermutation", "parents": meta_parents, "n_clones": n_clones}
        return messages, meta

    def __call__(self, parents, f_parents, f_norm, n_clones, ctx, rng):
        alpha = (mutation_intensity(f_norm, self.rho) if self.affinity_budget
                 else np.full(len(parents), self.fixed_alpha))
        groups = [list(range(len(parents)))] if self.batch_parents else [[i] for i in range(len(parents))]
        out: List[List[str]] = [[] for _ in parents]
        for gi, group in enumerate(groups):
            messages, meta = self.build_messages([parents[i] for i in group],
                                                 [f_parents[i] for i in group],
                                                 alpha[group], n_clones, ctx)
            meta["call_key"] = f"{ctx.get('run_key', '')}/g{ctx.get('generation', 0)}/b{gi}"
            self.stats.queries += 1
            self.stats.prompt_tokens_est += approx_tokens(messages[1]["content"])
            proposals: Dict[str, Any] = {}
            try:
                text = self.llm.complete(messages, meta)
                self.stats.completion_tokens_est += approx_tokens(text)
                parsed = extract_json(text)
                proposals = parsed.get("clones", {}) if isinstance(parsed, dict) else {}
                if isinstance(proposals, list):
                    proposals = {str(j): v for j, v in enumerate(proposals)}
            except Exception:
                self.stats.failed_queries += 1
            for local_id, i in enumerate(group):
                k = self.budget(alpha[i])
                raw = proposals.get(str(local_id), []) if isinstance(proposals, dict) else []
                clones = []
                for c in raw if isinstance(raw, list) else []:
                    if not isinstance(c, str) or len(clones) >= n_clones:
                        continue
                    c = _strip_fence(c)
                    self.stats.proposals += 1
                    n_changed = changed_lines(parents[i], c)
                    ok = 0 < n_changed <= k
                    self.stats.compliant += int(ok)
                    self.stats.step_log.append({"alpha": float(alpha[i]), "step": float(n_changed)})
                    if n_changed == 0 or c in clones:
                        continue
                    if self.enforce_budget and not ok:
                        self.stats.projected += 1  # here: discarded
                        continue
                    clones.append(c)
                self.stats.fallback_clones += n_clones - len(clones)
                out[i] = clones
        return out


def _strip_fence(code: str) -> str:
    code = code.strip()
    if code.startswith("```"):
        code = code.split("\n", 1)[1] if "\n" in code else ""
        code = code.rsplit("```", 1)[0]
    return code.strip() + "\n"


SYSTEM_CODE_INIT = (
    "You design heuristics for online bin packing as Python programs. "
    "Reply with a single JSON object and nothing else."
)


class CodeAntibodyGenerator:
    """Random (new) program antibodies generated by the LLM.

    Used for the initial population and for CLONALG's receptor editing.
    """

    def __init__(self, llm: LLMClient, seed_code: str = BEST_FIT):
        self.llm = llm
        self.seed_code = seed_code
        self.queries = 0
        self.failed = 0

    def __call__(self, n: int, rng: np.random.Generator, ctx: Dict[str, Any]) -> List[str]:
        if n <= 0:
            return []
        text_prompt = "\n".join([
            TASK_DESCRIPTION, "", "Example heuristic (best fit):", _code_block(self.seed_code), "",
            f"Write {n} new heuristics that differ from the example and from each other in "
            "their main idea. Each must be a complete definition of priority(item, bins).",
            'Answer format: {"heuristics": ["<code>", ...]}'])
        messages = [{"role": "system", "content": SYSTEM_CODE_INIT},
                    {"role": "user", "content": text_prompt}]
        key = ctx.get("init_key") if ctx.get("generation", 0) == 0 else None
        meta = {"kind": "code_init", "n": n, "seed_code": self.seed_code,
                "call_key": key or f"{ctx.get('run_key', '')}/g{ctx.get('generation', 0)}/new"}
        self.queries += 1
        codes: List[str] = []
        try:
            parsed = extract_json(self.llm.complete(messages, meta))
            codes = [_strip_fence(c) for c in parsed.get("heuristics", []) if isinstance(c, str)]
        except Exception:
            self.failed += 1
        while len(codes) < n:  # fall back to seed heuristics
            codes.append(SEED_HEURISTICS[int(rng.integers(len(SEED_HEURISTICS)))])
        return codes[:n]


# ---------------------------------------------------------------------------
# LMEA on programs
# ---------------------------------------------------------------------------
SYSTEM_CODE_LMEA = (
    "You are an evolutionary optimizer that evolves heuristics written as Python programs. "
    "You select parents, apply crossover, and apply mutation. "
    "Reply with a single JSON object and nothing else."
)


def lmea_code(evaluate, generator: CodeAntibodyGenerator, llm: LLMClient, max_evals: int,
              rng: np.random.Generator, pop_size: int = 8, n_offspring: int = 9,
              temperature: float = 1.0, temp_step: float = 0.1, patience: int = 3,
              max_temperature: float = 2.0, run_key: str = "", initial=None) -> Dict[str, Any]:
    t0 = time.time()
    stats = OperatorStats()
    evals, best_f, best_x, curve = 0, np.inf, None, []

    def ev(c):
        nonlocal evals, best_f, best_x
        f = float(evaluate(c))
        evals += 1
        if f < best_f:
            best_f, best_x = f, c
        curve.append((evals, best_f))
        return f

    pop = list(initial or [])
    if len(pop) < pop_size:
        pop += generator(pop_size - len(pop), rng, {"run_key": run_key, "generation": 0,
                                                    "init_key": f"init/{run_key.split('/')[-1]}"})
    fit = [ev(c) for c in pop]
    gen, stall, temp = 0, 0, temperature
    while evals < max_evals:
        gen += 1
        prev = min(fit)
        m = min(n_offspring, max_evals - evals)
        order = np.argsort(fit)
        lines = [TASK_DESCRIPTION, "", "Current population (index, fitness, program):"]
        for j, i in enumerate(order):
            lines += [f"[{j}] fitness {fit[i]:.4f}", _code_block(pop[i])]
        lines += ["", f"Generate {m} new heuristics that differ from all programs above and that "
                  "you expect to have lower fitness. For each new heuristic: 1. select two parents "
                  "from the population; 2. apply crossover to combine their ideas; 3. apply "
                  "mutation. Each must be a complete definition of priority(item, bins).",
                  'Answer format: {"selected_parents": [[i, j], ...], "offspring": ["<code>", ...]}']
        messages = [{"role": "system", "content": SYSTEM_CODE_LMEA},
                    {"role": "user", "content": "\n".join(lines)}]
        meta = {"kind": "code_lmea", "population": [pop[i] for i in order], "n_offspring": m,
                "call_key": f"{run_key}/g{gen}"}
        stats.queries += 1
        stats.prompt_tokens_est += approx_tokens(messages[1]["content"])
        kids: List[str] = []
        try:
            text = llm.complete(messages, meta, temperature=temp)
            stats.completion_tokens_est += approx_tokens(text)
            parsed = extract_json(text)
            for c in parsed.get("offspring", []) if isinstance(parsed, dict) else []:
                if isinstance(c, str):
                    stats.proposals += 1
                    kids.append(_strip_fence(c))
        except Exception:
            stats.failed_queries += 1
        kids = kids[:m]
        stats.fallback_clones += m - len(kids)
        if not kids:  # nothing usable: skip evaluation but count the generation
            stall += 1
            if stall >= patience:
                temp, stall = min(max_temperature, temp + temp_step), 0
            if stats.failed_queries > 3 * max_evals:
                break
            continue
        kf = [ev(c) for c in kids]
        allp, allf = pop + kids, fit + kf
        idx = np.argsort(allf)[:pop_size]
        pop, fit = [allp[i] for i in idx], [allf[i] for i in idx]
        if min(fit) < prev:
            stall = 0
        else:
            stall += 1
            if stall >= patience:
                temp, stall = min(max_temperature, temp + temp_step), 0
    st = stats.as_dict()
    st["final_temperature"] = temp
    st["generator_queries"] = generator.queries
    return {"best_f": best_f, "best_x": best_x, "evals": evals, "generations": gen,
            "curve": curve, "stats": st, "step_log": [], "time_s": time.time() - t0}
