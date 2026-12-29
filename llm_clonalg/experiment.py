"""Experiment runner: algorithms x problems x independent runs.

Every finished run is appended as one JSON line to ``<out_dir>/runs.jsonl``.
Runs already present are skipped, so an interrupted Colab session resumes
where it stopped (keep ``out_dir`` on Google Drive). LLM responses are
cached in ``<out_dir>/llm_cache.jsonl`` for the same reason.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import os
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from . import binpacking as bp
from .baselines import cma_es, differential_evolution, lmea, real_coded_ga
from .benchmarks import Problem, make_problem
from .clonalg import CLONALGConfig, clonalg
from .llm import LLMClient
from .operators import GaussianHypermutation, LLMHypermutation, RandomBudgetHypermutation

CONTINUOUS_ALGORITHMS = ["CLONALG", "GA", "LMEA", "LLM-CLONALG", "LLM-CLONALG-fixed"]
BINPACKING_ALGORITHMS = ["CLONALG-param", "GA-param", "LMEA-code", "LLM-CLONALG-code"]
LLM_ALGORITHMS = {"LMEA", "LLM-CLONALG", "LLM-CLONALG-fixed", "LLM-CLONALG-free",
                  "LMEA-code", "LLM-CLONALG-code"}
# Reference algorithms without LLM, requested by reviewers' standards (Sec. "Controls").
CONTROL_ALGORITHMS = ["RANDOM-BUDGET", "DE", "CMA-ES"]
# One-at-a-time sensitivity around the defaults (rho=3, r_max=0.5, m=5); the defaults
# themselves come from the paper run (same seeds). "@" separates the base algorithm
# from the parameter it changes; for CLONALG, r_max is the Gaussian sigma_max.
SENSITIVITY_LLM = ["LLM-CLONALG@rho=1", "LLM-CLONALG@rho=5", "LLM-CLONALG@r_max=0.25",
                   "LLM-CLONALG@r_max=1", "LLM-CLONALG@m=0", "LLM-CLONALG@m=10"]
SENSITIVITY_CLASSICAL = ["CLONALG@rho=1", "CLONALG@rho=5", "CLONALG@r_max=0.25", "CLONALG@r_max=1"]


def split_variant(algo: str):
    """'LLM-CLONALG@rho=1' -> ('LLM-CLONALG', {'rho': 1.0})."""
    if "@" not in algo:
        return algo, {}
    base, spec = algo.split("@", 1)
    over = {}
    for item in spec.split(","):
        k, v = item.split("=")
        over[k.strip()] = float(v)
    return base, over


def is_llm_algorithm(algo: str) -> bool:
    return split_variant(algo)[0] in LLM_ALGORITHMS


@dataclass
class ContinuousConfig:
    function_ids: Sequence[int] = (1, 2, 3, 8, 10, 15, 17, 19)
    dims: Sequence[int] = (5, 10)
    instance: int = 1
    runs: int = 30
    max_evals: int = 1000
    algorithms: Sequence[str] = tuple(CONTINUOUS_ALGORITHMS)
    clonalg: CLONALGConfig = field(default_factory=lambda: CLONALGConfig(
        pop_size=10, n_select=5, n_clones=4, n_replace=2, max_evals=1000, n_memory=5))
    rho: float = 3.0
    r_max: float = 0.5            # LLM edit radius and Gaussian sigma (fraction of range), tuned on classical CLONALG
    ga_pop: int = 20
    lmea_pop: int = 10
    lmea_offspring: int = 22      # equal to CLONALG evaluations per generation
    lmea_patience: int = 4        # 8% of the generations, as K=20 of G=250 in LMEA
    seed: int = 2026


@dataclass
class BinPackingConfig:
    runs: int = 30
    max_evals: int = 200
    train_instances: int = 5
    train_items: int = 500
    test_instances: int = 5
    test_items: int = 5000
    algorithms: Sequence[str] = tuple(BINPACKING_ALGORITHMS)
    clonalg: CLONALGConfig = field(default_factory=lambda: CLONALGConfig(
        pop_size=8, n_select=4, n_clones=2, n_replace=1, max_evals=200, n_memory=2))
    rho: float = 3.0
    max_lines: int = 12
    sigma_max: float = 0.2
    ga_pop: int = 8
    lmea_pop: int = 8
    lmea_offspring: int = 9
    lmea_patience: int = 3
    seed: int = 7
    eval_workers: int = 2
    eval_timeout: float = 30.0


PROFILES = {
    # Offline check of the whole pipeline (use with MockLLM; zero cost).
    "smoke": dict(
        continuous=dict(function_ids=(1, 3), dims=(5,), runs=2, max_evals=200),
        binpacking=dict(runs=1, max_evals=30, train_instances=2, train_items=200,
                        test_instances=1, test_items=1000)),
    # Small paid run to check the API, prompts, and cost (about 2 USD with gpt-4o-mini).
    "pilot": dict(
        continuous=dict(function_ids=(1, 3, 15), dims=(5,), runs=5),
        binpacking=dict(runs=2, max_evals=60)),
    # Configuration reported in the paper.
    "paper": dict(continuous=dict(), binpacking=dict()),
    # Reference algorithms without LLM on the paper's problems (runs in minutes).
    "controls": dict(continuous=dict(algorithms=tuple(CONTROL_ALGORITHMS)), binpacking=None),
    # Parameter sensitivity on four landscapes at D=10 (about 16,200 LLM queries).
    "sensitivity": dict(
        continuous=dict(function_ids=(1, 3, 10, 15), dims=(10,), runs=15,
                        algorithms=tuple(SENSITIVITY_CLASSICAL + SENSITIVITY_LLM)),
        binpacking=None),
    # Multi-model study (CEC 2027): the same algorithm with one LLM per result folder. New
    # problem instance and new seeds, so no run is shared with the paper profile. All models
    # and controls start each run from the same initial population. 5,400 queries per model.
    "models": dict(
        continuous=dict(function_ids=(1, 3, 10, 15), dims=(10,), runs=30, instance=2,
                        seed=500_000, algorithms=("LLM-CLONALG",)),
        binpacking=None),
    "models-controls": dict(
        continuous=dict(function_ids=(1, 3, 10, 15), dims=(10,), runs=30, instance=2,
                        seed=500_000, algorithms=("CLONALG", "RANDOM-BUDGET")),
        binpacking=None),
}


def make_configs(profile: str = "pilot", **overrides):
    p = PROFILES[profile]
    c = ContinuousConfig(**{**p["continuous"], **overrides.get("continuous", {})})
    c.clonalg.max_evals = c.max_evals
    if p["binpacking"] is None:
        return c, None
    b = BinPackingConfig(**{**p["binpacking"], **overrides.get("binpacking", {})})
    b.clonalg.max_evals = b.max_evals
    return c, b


# ---------------------------------------------------------------------------
# Single runs
# ---------------------------------------------------------------------------
def _subsample_curve(curve, max_evals, n_points=50):
    grid = np.unique(np.linspace(1, max_evals, n_points).astype(int))
    ev = np.array([e for e, _ in curve])
    fv = np.array([f for _, f in curve])
    out = []
    for g in grid:
        j = np.searchsorted(ev, g, side="right") - 1
        out.append([int(g), float(fv[j]) if j >= 0 else float("inf")])
    return out


def run_continuous(algo: str, fid: int, dim: int, run: int, cfg: ContinuousConfig,
                   llm: Optional[LLMClient]) -> Dict[str, Any]:
    problem = make_problem(fid, dim, cfg.instance)
    seed = cfg.seed + 1000 * run + 7 * fid + dim
    rng = np.random.default_rng(seed)
    run_key = f"cont/{algo}/{problem.id}/r{run}"
    lo, hi = problem.lower, problem.upper

    def rand(n, rng_, ctx):
        return [rng_.uniform(lo, hi) for _ in range(n)]

    ctx = {"lower": lo, "upper": hi, "run_key": run_key}
    base, over = split_variant(algo)
    rho = over.get("rho", cfg.rho)
    r_max = over.get("r_max", cfg.r_max)
    n_memory = int(over.get("m", cfg.clonalg.n_memory))
    ccfg = cfg.clonalg
    if n_memory != ccfg.n_memory:  # the archive must hold as many solutions as the prompt shows
        ccfg = replace(ccfg, n_memory=n_memory)
    if base == "CLONALG":
        res = clonalg(problem, rand, GaussianHypermutation(rho, r_max), cfg.clonalg, rng, ctx)
    elif base == "RANDOM-BUDGET":
        res = clonalg(problem, rand, RandomBudgetHypermutation(rho, r_max), cfg.clonalg, rng, ctx)
    elif base.startswith("LLM-CLONALG"):
        op = LLMHypermutation(llm, rho=rho, r_max=r_max, n_memory=n_memory,
                              affinity_budget=(base != "LLM-CLONALG-fixed"),
                              enforce_budget=(base != "LLM-CLONALG-free"))
        res = clonalg(problem, rand, op, ccfg, rng, ctx)
    elif base == "GA":
        res = real_coded_ga(problem, cfg.max_evals, rng, pop_size=cfg.ga_pop)
    elif base == "DE":
        res = differential_evolution(problem, cfg.max_evals, rng, pop_size=cfg.ga_pop)
    elif base == "CMA-ES":
        res = cma_es(problem, cfg.max_evals, rng)
    elif base == "LMEA":
        res = lmea(problem, llm, cfg.max_evals, rng, pop_size=cfg.lmea_pop,
                   n_offspring=cfg.lmea_offspring, patience=cfg.lmea_patience, run_key=run_key)
    else:
        raise ValueError(algo)
    step_log = res.get("step_log", [])
    if len(step_log) > 400:
        idx = np.linspace(0, len(step_log) - 1, 400).astype(int)
        step_log = [step_log[i] for i in idx]
    return {
        "task": "continuous", "algorithm": algo, "problem": problem.name, "fid": fid, "dim": dim,
        "run": run, "seed": seed, "best_f": res["best_f"], "evals": res["evals"],
        "generations": res["generations"], "time_s": res["time_s"], "stats": res["stats"],
        "curve": _subsample_curve(res["curve"], cfg.max_evals), "step_log": step_log,
        "best_x": None if res["best_x"] is None else np.asarray(res["best_x"]).tolist(),
    }


class _BinPackingContext:
    def __init__(self, cfg: BinPackingConfig):
        self.cfg = cfg
        self.train = bp.weibull_instances(cfg.train_instances, cfg.train_items, seed=cfg.seed)
        self.test = bp.weibull_instances(cfg.test_instances, cfg.test_items, seed=cfg.seed + 1)
        self.evaluator = bp.CodeEvaluator(self.train, cfg.eval_timeout, cfg.eval_workers)
        self.test_evaluator = bp.CodeEvaluator(self.test, cfg.eval_timeout * 20, cfg.eval_workers)

    def close(self):
        self.evaluator.close()
        self.test_evaluator.close()


def binpacking_reference(ctx: _BinPackingContext) -> List[Dict[str, Any]]:
    out = []
    for name, code in (("BestFit", bp.BEST_FIT), ("FirstFit", bp.FIRST_FIT)):
        out.append({"task": "binpacking", "algorithm": name, "problem": "weibull", "run": 0,
                    "train_f": ctx.evaluator(code), "test_f": ctx.test_evaluator(code),
                    "best_x": code, "evals": 1, "stats": {}, "curve": []})
    return out


def run_binpacking(algo: str, run: int, ctx: _BinPackingContext,
                   llm: Optional[LLMClient]) -> Dict[str, Any]:
    cfg = ctx.cfg
    seed = cfg.seed + 1000 * run
    rng = np.random.default_rng(seed)
    run_key = f"bp/{algo}/r{run}"
    code_eval = ctx.evaluator
    extra: Dict[str, Any] = {}
    if algo in ("CLONALG-param", "GA-param"):
        lo, hi = -np.ones(bp.N_FEATURES), np.ones(bp.N_FEATURES)
        best_fit_w = np.eye(bp.N_FEATURES)[0]

        def evaluate(w):
            try:
                with np.errstate(all="ignore"):
                    return bp.excess_percent(bp.param_priority(w), ctx.train)
            except Exception:
                return float("inf")

        if algo == "CLONALG-param":
            def rand(n, rng_, c):
                return [rng_.uniform(lo, hi) for _ in range(n)]
            res = clonalg(evaluate, rand, GaussianHypermutation(cfg.rho, cfg.sigma_max), cfg.clonalg,
                          rng, {"lower": lo, "upper": hi}, initial=[best_fit_w])
        else:
            prob = Problem("binpacking_weights", bp.N_FEATURES, evaluate, lo, hi)
            res = real_coded_ga(prob, cfg.max_evals, rng, pop_size=cfg.ga_pop)
        w = np.asarray(res["best_x"])
        test_f = bp.excess_percent(bp.param_priority(w), ctx.test)
        best_repr = w.tolist()
    elif algo in ("LLM-CLONALG-code", "LMEA-code"):
        gen = bp.CodeAntibodyGenerator(llm)
        init_ctx = {"run_key": run_key, "generation": 0, "init_key": f"bp/init/r{run}"}
        # Same seeded initial population for both LLM methods (identical with the cache).
        initial = [bp.BEST_FIT] + gen(cfg.clonalg.pop_size - 1, rng, init_ctx)
        if algo == "LLM-CLONALG-code":
            op = bp.CodeLLMHypermutation(llm, rho=cfg.rho, max_lines=cfg.max_lines,
                                         n_memory=cfg.clonalg.n_memory)
            res = clonalg(code_eval, gen, op, cfg.clonalg, rng, {"run_key": run_key}, initial=initial)
        else:
            res = bp.lmea_code(code_eval, gen, llm, cfg.max_evals, rng, pop_size=cfg.lmea_pop,
                               n_offspring=cfg.lmea_offspring, patience=cfg.lmea_patience,
                               run_key=run_key, initial=initial)
        res["stats"]["generator_queries"] = gen.queries
        res["stats"]["queries_total"] = res["stats"].get("queries", 0) + gen.queries
        test_f = ctx.test_evaluator(res["best_x"])
        best_repr = res["best_x"]
        extra["timeouts"] = code_eval.timeouts
    else:
        raise ValueError(algo)
    step_log = res.get("step_log", [])[:400]
    return {"task": "binpacking", "algorithm": algo, "problem": "weibull", "run": run, "seed": seed,
            "train_f": res["best_f"], "test_f": test_f, "evals": res["evals"],
            "generations": res["generations"], "time_s": res["time_s"], "stats": res["stats"],
            "curve": _subsample_curve(res["curve"], cfg.max_evals, 25), "step_log": step_log,
            "best_x": best_repr, **extra}


# ---------------------------------------------------------------------------
# Batch execution with resume
# ---------------------------------------------------------------------------
def _key(rec: Dict[str, Any]) -> str:
    if rec["task"] == "continuous":
        return f"continuous|{rec['algorithm']}|{rec['fid']}|{rec['dim']}|{rec['run']}"
    return f"binpacking|{rec['algorithm']}|{rec['run']}"


def load_runs(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def run_all(out_dir: str, cont: Optional[ContinuousConfig], binp: Optional[BinPackingConfig],
            llm: Optional[LLMClient], workers: int = 8, progress: bool = True,
            heartbeat_s: float = 30.0) -> List[Dict[str, Any]]:
    """Run every missing job and return all runs (old and new)."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "runs.jsonl")
    done = {_key(r) for r in load_runs(path)}
    lock = threading.Lock()
    jobs: List[tuple] = []
    if cont is not None:
        for algo in cont.algorithms:
            for dim in cont.dims:
                for fid in cont.function_ids:
                    for run in range(cont.runs):
                        k = f"continuous|{algo}|{fid}|{dim}|{run}"
                        if k not in done:
                            jobs.append(("c", algo, fid, dim, run))
    bctx = None
    if binp is not None:
        for algo in binp.algorithms:
            for run in range(binp.runs):
                if f"binpacking|{algo}|{run}" not in done:
                    jobs.append(("b", algo, run))
        need_ref = "binpacking|BestFit|0" not in done
        if jobs or need_ref:
            bctx = _BinPackingContext(binp)
            if need_ref:
                with open(path, "a") as fh:
                    for rec in binpacking_reference(bctx):
                        fh.write(json.dumps(rec, default=_json_default) + "\n")
    needs_llm = any(is_llm_algorithm(j[1]) for j in jobs)
    if needs_llm and llm is None:
        raise ValueError("LLM-based algorithms requested but no LLM client was given")

    pbar = None
    if progress:
        try:
            from tqdm.auto import tqdm
            pbar = tqdm(total=len(jobs), desc="runs")
        except Exception:
            pbar = None

    n_done = [0]

    def work(job):
        try:
            if job[0] == "c":
                rec = run_continuous(job[1], job[2], job[3], job[4], cont, llm)
            else:
                rec = run_binpacking(job[1], job[2], bctx, llm)
        except Exception:
            print(f"Job {job} failed:\n{traceback.format_exc()}")
            return
        with lock:
            with open(path, "a") as fh:
                fh.write(json.dumps(rec, default=_json_default) + "\n")
            n_done[0] += 1
        if pbar is not None:
            pbar.update(1)

    # Heartbeat: LLM runs are slow, so show live call counts between run completions.
    stop = threading.Event()
    status = getattr(llm, "status", None) if needs_llm else None

    def heartbeat():
        while not stop.wait(heartbeat_s):
            try:
                line = status()
            except Exception:
                continue
            if pbar is not None:
                pbar.set_postfix_str(line, refresh=True)
            else:  # plain log lines, e.g., in a batch job
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} runs {n_done[0]}/{len(jobs)} {line}",
                      flush=True)

    hb = threading.Thread(target=heartbeat, daemon=True) if status else None
    if hb is not None:
        hb.start()
    try:
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work, jobs))
    finally:
        stop.set()
        if pbar is not None:
            pbar.close()
        if bctx is not None:
            bctx.close()
    return load_runs(path)
