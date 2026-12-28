"""Baselines: a real-coded genetic algorithm and LMEA.

* :func:`real_coded_ga` is a generational GA with binary tournament
  selection, simulated binary crossover (SBX; Deb and Agrawal, 1995),
  polynomial mutation, and elitism.
* :func:`lmea` adapts LMEA (Liu et al., 2024), in which the LLM itself
  selects parents and performs crossover and mutation from a prompt that
  lists the current population and its fitness. The population is updated
  by (mu + lambda) truncation, and the sampling temperature grows by
  ``temp_step`` whenever the best solution has not improved for
  ``patience`` generations, as in the original method. The original paper
  addressed the TSP; here the solutions are real vectors (or programs, see
  ``binpacking.py``).
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .llm import LLMClient, approx_tokens, extract_json
from .operators import OperatorStats, _fmt_vec


# ---------------------------------------------------------------------------
# Real-coded GA
# ---------------------------------------------------------------------------
def _sbx(p1, p2, lo, hi, eta, rng):
    u = rng.random(p1.size)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    swap = rng.random(p1.size) < 0.5  # exchange genes between children
    c1[swap], c2[swap] = c2[swap].copy(), c1[swap].copy()
    return np.clip(c1, lo, hi), np.clip(c2, lo, hi)


def _poly_mut(x, lo, hi, eta, pm, rng):
    y = x.copy()
    for i in range(x.size):
        if rng.random() < pm:
            u = rng.random()
            delta = (2 * u) ** (1 / (eta + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta + 1))
            y[i] = x[i] + delta * (hi[i] - lo[i])
    return np.clip(y, lo, hi)


def real_coded_ga(problem, max_evals: int, rng: np.random.Generator, pop_size: int = 20,
                  pc: float = 0.9, eta_c: float = 15.0, eta_m: float = 20.0,
                  pm: Optional[float] = None, elite: int = 1) -> Dict[str, Any]:
    t0 = time.time()
    lo, hi = problem.lower, problem.upper
    d = lo.size
    pm = 1.0 / d if pm is None else pm
    evals, best_f, best_x, curve = 0, np.inf, None, []

    def ev(x):
        nonlocal evals, best_f, best_x
        f = float(problem(x))
        evals += 1
        if f < best_f:
            best_f, best_x = f, x
        curve.append((evals, best_f))
        return f

    pop = [rng.uniform(lo, hi) for _ in range(pop_size)]
    fit = np.array([ev(x) for x in pop])
    gen = 0
    while evals < max_evals:
        gen += 1
        order = np.argsort(fit)
        new = [pop[i] for i in order[:elite]]
        new_f = [fit[i] for i in order[:elite]]

        def tour():
            a, b = rng.integers(pop_size, size=2)
            return pop[a] if fit[a] < fit[b] else pop[b]

        while len(new) < pop_size and evals < max_evals:
            p1, p2 = tour(), tour()
            if rng.random() < pc:
                c1, c2 = _sbx(p1, p2, lo, hi, eta_c, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()
            for c in (c1, c2):
                if len(new) < pop_size and evals < max_evals:
                    c = _poly_mut(c, lo, hi, eta_m, pm, rng)
                    new.append(c)
                    new_f.append(ev(c))
        pop, fit = new, np.array(new_f)
    return {"best_f": best_f, "best_x": best_x, "evals": evals, "generations": gen,
            "curve": curve, "stats": {}, "step_log": [], "time_s": time.time() - t0}


# ---------------------------------------------------------------------------
# Reference optimizers without LLM: DE and CMA-ES
# ---------------------------------------------------------------------------
class _Tracker:
    def __init__(self, problem, max_evals):
        self.problem, self.max_evals = problem, max_evals
        self.evals, self.best_f, self.best_x, self.curve = 0, np.inf, None, []

    def __call__(self, x):
        f = float(self.problem(x))
        self.evals += 1
        if f < self.best_f:
            self.best_f, self.best_x = f, np.array(x, dtype=float)
        self.curve.append((self.evals, self.best_f))
        return f

    def result(self, gen, t0):
        return {"best_f": self.best_f, "best_x": self.best_x, "evals": self.evals, "generations": gen,
                "curve": self.curve, "stats": {}, "step_log": [], "time_s": time.time() - t0}


def differential_evolution(problem, max_evals: int, rng: np.random.Generator, pop_size: int = 20,
                           F: float = 0.5, CR: float = 0.9) -> Dict[str, Any]:
    """DE/rand/1/bin (Storn and Price, 1997) with bounce-back to the box."""
    t0 = time.time()
    lo, hi = problem.lower, problem.upper
    d = lo.size
    ev = _Tracker(problem, max_evals)
    pop = rng.uniform(lo, hi, size=(pop_size, d))
    fit = np.array([ev(x) for x in pop])
    gen = 0
    while ev.evals < max_evals:
        gen += 1
        for i in range(pop_size):
            if ev.evals >= max_evals:
                break
            a, b, c = rng.choice([j for j in range(pop_size) if j != i], size=3, replace=False)
            v = pop[a] + F * (pop[b] - pop[c])
            v = np.where(v < lo, lo + rng.random(d) * (pop[a] - lo), v)
            v = np.where(v > hi, hi - rng.random(d) * (hi - pop[a]), v)
            mask = rng.random(d) < CR
            mask[rng.integers(d)] = True
            u = np.where(mask, v, pop[i])
            fu = ev(u)
            if fu <= fit[i]:
                pop[i], fit[i] = u, fu
    return ev.result(gen, t0)


def cma_es(problem, max_evals: int, rng: np.random.Generator, sigma0: float = 0.3) -> Dict[str, Any]:
    """CMA-ES (pycma) with default settings and population size.

    The initial mean is uniform in the box and the initial step size is
    ``sigma0`` times the range of the variables. If a run meets a pycma stopping
    criterion before the evaluation budget, it restarts from a new random mean.
    """
    import cma

    t0 = time.time()
    lo, hi = problem.lower, problem.upper
    rng_range = float(np.max(hi - lo))
    ev = _Tracker(problem, max_evals)
    es = cma.CMAEvolutionStrategy(
        rng.uniform(lo, hi).tolist(), sigma0 * rng_range,
        {"bounds": [lo.tolist(), hi.tolist()], "maxfevals": max_evals, "verbose": -9,
         "seed": int(rng.integers(1, 2**31 - 1))})
    gen = 0
    while ev.evals < max_evals:
        xs = es.ask()
        xs = xs[: max_evals - ev.evals]
        fs = [ev(np.clip(x, lo, hi)) for x in xs]
        gen += 1
        if len(xs) < es.popsize:
            break
        es.tell(xs, fs)
        if es.stop() and "maxfevals" not in es.stop():
            # local convergence before the budget: restart from a new random mean
            es = cma.CMAEvolutionStrategy(
                rng.uniform(lo, hi).tolist(), sigma0 * rng_range,
                {"bounds": [lo.tolist(), hi.tolist()], "maxfevals": max_evals - ev.evals,
                 "verbose": -9, "seed": int(rng.integers(1, 2**31 - 1))})
    return ev.result(gen, t0)


# ---------------------------------------------------------------------------
# LMEA (continuous adaptation)
# ---------------------------------------------------------------------------
SYSTEM_LMEA = (
    "You are an evolutionary optimizer. You receive a population of candidate solutions "
    "with their objective values and generate new candidate solutions by selecting parents, "
    "applying crossover, and applying mutation. Reply with a single JSON object and nothing else."
)


def lmea_messages(population, fitness, n_offspring, lo, hi, gen, evals, max_evals, decimals=4):
    d = lo.size
    order = np.argsort(fitness)
    lines = [
        f"Problem: minimize an unknown function f of {d} real variables, each in "
        f"[{lo[0]:g}, {hi[0]:g}]. Lower f is better.",
        f"Generation {gen}; function evaluations used: {evals} of {max_evals}.",
        "",
        "Current population (index: solution, objective value):",
    ]
    for j, i in enumerate(order):
        lines.append(f"{j}: x={_fmt_vec(population[i], decimals)}, f={fitness[i]:.6g}")
    lines += [
        "",
        f"Generate {n_offspring} new solutions that are different from all solutions above and "
        "that you expect to have lower objective values. Follow these steps, repeating them "
        "for each new solution:",
        "1. Select two parents from the current population.",
        "2. Apply crossover to the two parents to produce an offspring.",
        "3. Apply mutation to the offspring.",
        f"Round every coordinate to {decimals} decimals.",
        'Answer format: {"selected_parents": [[i, j], ...], "offspring": [[x_1, ..., x_D], ...]}',
    ]
    return [{"role": "system", "content": SYSTEM_LMEA},
            {"role": "user", "content": "\n".join(lines)}]


def lmea(problem, llm: LLMClient, max_evals: int, rng: np.random.Generator, pop_size: int = 10,
         n_offspring: int = 22, temperature: float = 1.0, temp_step: float = 0.1,
         patience: int = 4, max_temperature: float = 2.0, run_key: str = "") -> Dict[str, Any]:
    t0 = time.time()
    lo, hi = problem.lower, problem.upper
    d = lo.size
    stats = OperatorStats()
    evals, best_f, best_x, curve = 0, np.inf, None, []

    def ev(x):
        nonlocal evals, best_f, best_x
        f = float(problem(x))
        evals += 1
        if f < best_f:
            best_f, best_x = f, x
        curve.append((evals, best_f))
        return f

    pop = [rng.uniform(lo, hi) for _ in range(pop_size)]
    fit = [ev(x) for x in pop]
    gen, stall, temp = 0, 0, temperature
    while evals < max_evals:
        gen += 1
        prev_best = min(fit)
        m = min(n_offspring, max_evals - evals)
        messages = lmea_messages(pop, np.array(fit), m, lo, hi, gen, evals, max_evals)
        meta = {"kind": "lmea", "population": [p.tolist() for p in pop], "n_offspring": m,
                "lower": lo.tolist(), "upper": hi.tolist(), "call_key": f"{run_key}/g{gen}"}
        stats.queries += 1
        stats.prompt_tokens_est += approx_tokens(messages[1]["content"] + messages[0]["content"])
        kids: List[np.ndarray] = []
        try:
            text = llm.complete(messages, meta, temperature=temp)
            stats.completion_tokens_est += approx_tokens(text)
            parsed = extract_json(text)
            for c in parsed.get("offspring", []) if isinstance(parsed, dict) else []:
                try:
                    c = np.asarray(c, dtype=float).reshape(-1)
                except Exception:
                    continue
                if c.size == d and np.all(np.isfinite(c)):
                    stats.proposals += 1
                    kids.append(np.clip(c, lo, hi))
        except Exception:
            stats.failed_queries += 1
        kids = kids[:m]
        if len(kids) < m:  # fill with uniform random solutions (counted)
            stats.fallback_clones += m - len(kids)
            kids += [rng.uniform(lo, hi) for _ in range(m - len(kids))]
        kf = [ev(c) for c in kids]
        allp, allf = pop + kids, fit + kf
        order = np.argsort(allf)[:pop_size]
        pop, fit = [allp[i] for i in order], [allf[i] for i in order]
        if min(fit) < prev_best:
            stall = 0
        else:
            stall += 1
            if stall >= patience:
                temp = min(max_temperature, temp + temp_step)
                stall = 0
    st = stats.as_dict()
    st["final_temperature"] = temp
    return {"best_f": best_f, "best_x": best_x, "evals": evals, "generations": gen,
            "curve": curve, "stats": st, "step_log": [], "time_s": time.time() - t0}
