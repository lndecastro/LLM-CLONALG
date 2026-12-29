"""CLONALG for optimization with a pluggable hypermutation operator.

The loop follows the optimization version of CLONALG in de Castro and
Von Zuben (2002):

1. Initialization: create a population of N antibodies at random.
2. Affinity evaluation: evaluate every antibody.
3. Selection and cloning: select the n best antibodies and generate N_c
   clones of each.
4. Affinity maturation: hypermutate each clone with an intensity that is
   inversely proportional to the affinity of its parent.
5. Re-selection: the best clone of each parent replaces it if it is
   better (this keeps the memory of good solutions).
6. Receptor editing: replace the d worst antibodies with new random ones.
7. Repeat steps 2-6 until the evaluation budget is exhausted.

The same engine runs classical CLONALG (Gaussian hypermutation),
LLM-CLONALG (LLM hypermutation), and the ablations, so the algorithms
differ only in the operator.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .operators import normalized_affinity, rank_affinity


@dataclass
class CLONALGConfig:
    pop_size: int = 10          # N
    n_select: int = 5           # n
    n_clones: int = 4           # N_c (clones per selected antibody)
    n_replace: int = 2          # d
    max_evals: int = 1000
    n_memory: int = 5           # archive size passed to the operator as context
    # How affinities for the inverse-affinity law are normalized:
    # "selected": rank among the n selected antibodies (best -> alpha = exp(-rho), worst
    #             selected -> alpha = 1); "population": min-max over the whole population
    #             (de Castro and Von Zuben, 2002).
    affinity_scope: str = "selected"


class Archive:
    """Best distinct solutions found so far (used as prompt memory)."""

    def __init__(self, size: int):
        self.size = size
        self.items: List[tuple] = []

    def add(self, x, f):
        for xi, fi in self.items:
            if _same(xi, x):
                return
        self.items.append((x, f))
        self.items.sort(key=lambda t: t[1])
        del self.items[self.size:]


def _finite(fit) -> np.ndarray:
    """Replace infinite objective values (invalid antibodies) by the worst finite one."""
    f = np.asarray(fit, dtype=float)
    ok = np.isfinite(f)
    if not ok.any():
        return np.zeros_like(f)
    return np.where(ok, f, f[ok].max())


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b)
    return a == b


def clonalg(evaluate: Callable[[Any], float],
            random_antibodies: Callable[[int, np.random.Generator, Dict[str, Any]], List[Any]],
            hypermutation,
            cfg: CLONALGConfig,
            rng: np.random.Generator,
            ctx: Optional[Dict[str, Any]] = None,
            initial: Optional[List[Any]] = None) -> Dict[str, Any]:
    """Run CLONALG and return the best solution, curve, and operator stats."""
    ctx = dict(ctx or {})
    if hasattr(hypermutation, "reset"):
        hypermutation.reset()
    t0 = time.time()
    evals = 0
    archive = Archive(max(cfg.n_memory, 1))
    curve: List[tuple] = []
    best_f = np.inf
    best_x = None

    def ev(x):
        nonlocal evals, best_f, best_x
        f = float(evaluate(x))
        if not np.isfinite(f):
            f = np.inf
        evals += 1
        archive.add(x, f)
        if f < best_f:
            best_f, best_x = f, x
        curve.append((evals, best_f))
        return f

    pop = list(initial) if initial else []
    if len(pop) < cfg.pop_size:
        pop += random_antibodies(cfg.pop_size - len(pop), rng, ctx)
    pop = pop[: cfg.pop_size]
    fit = [ev(x) for x in pop]
    gen = 0
    clones_evaluated = clones_improving = 0  # clones better than their parent
    idle = 0  # generations without any evaluation (e.g., every LLM proposal rejected)
    while evals < cfg.max_evals and idle < 20:
        gen += 1
        evals_at_start = evals
        order = np.argsort(fit)
        sel = order[: cfg.n_select]
        if cfg.affinity_scope == "population":
            f_norm_sel = normalized_affinity(_finite(fit))[sel]
        elif cfg.affinity_scope == "selected":
            f_norm_sel = rank_affinity(_finite(fit)[sel])
        else:
            raise ValueError(f"unknown affinity_scope {cfg.affinity_scope!r}")
        ctx.update(generation=gen, evals=evals, max_evals=cfg.max_evals,
                   memory=list(archive.items))
        parents = [pop[i] for i in sel]
        clones = hypermutation(parents, [fit[i] for i in sel], f_norm_sel,
                               cfg.n_clones, ctx, rng)
        for i, cl in zip(sel, clones):
            best_c, best_cf, parent_f = None, np.inf, fit[i]
            for c in cl:
                if evals >= cfg.max_evals:
                    break
                fc = ev(c)
                clones_evaluated += 1
                clones_improving += int(fc < parent_f)
                if fc < best_cf:
                    best_c, best_cf = c, fc
            if best_c is not None and best_cf < fit[i]:
                pop[i], fit[i] = best_c, best_cf
        if evals < cfg.max_evals and cfg.n_replace > 0:
            worst = np.argsort(fit)[::-1][: cfg.n_replace]
            newcomers = random_antibodies(len(worst), rng, ctx)
            for i, x in zip(worst, newcomers):
                if evals >= cfg.max_evals:
                    break
                pop[i], fit[i] = x, ev(x)
        idle = idle + 1 if evals == evals_at_start else 0
    stats = hypermutation.stats.as_dict() if hasattr(hypermutation, "stats") else {}
    stats.update(clones_evaluated=clones_evaluated, clones_improving=clones_improving)
    step_log = getattr(getattr(hypermutation, "stats", None), "step_log", [])
    return {"best_f": best_f, "best_x": best_x, "evals": evals, "generations": gen,
            "curve": curve, "stats": stats, "step_log": step_log,
            "time_s": time.time() - t0}
