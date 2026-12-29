"""Hypermutation operators for real-valued antibodies.

Both operators implement the inverse-affinity law of CLONALG
(de Castro and Von Zuben, 2002): the mutation intensity of an antibody is
alpha = exp(-rho * f_norm), where f_norm in [0, 1] is its normalized
affinity (1 for the best antibody of the current population).

* :class:`GaussianHypermutation` is the classical operator: each clone is
  the parent plus Gaussian noise whose standard deviation is
  ``alpha * sigma_max * (upper - lower)``.
* :class:`LLMHypermutation` asks a language model for the clones. alpha is
  turned into an explicit *edit budget* written in the prompt (maximum
  number of coordinates that may change and maximum change per
  coordinate). Proposals are then projected onto the budget, so the
  inverse-affinity law holds exactly even when the model ignores the
  instruction; the fraction of proposals that needed no projection is
  logged as the model's *budget compliance*.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .llm import LLMClient, LLMUnavailable, approx_tokens, extract_json


def normalized_affinity(f: Sequence[float]) -> np.ndarray:
    """Map objective values (minimization) to affinities in [0, 1]; best -> 1."""
    f = np.asarray(f, dtype=float)
    fmin, fmax = np.min(f), np.max(f)
    if not np.isfinite(fmax) or fmax - fmin < 1e-300:
        return np.ones_like(f)
    return (fmax - f) / (fmax - fmin)


def rank_affinity(f: Sequence[float]) -> np.ndarray:
    """Rank-based affinities in [0, 1] (minimization): best -> 1, worst -> 0, ties share
    their average rank. Unlike min-max scaling, one very poor antibody cannot squeeze all
    the others to affinity ~1."""
    f = np.asarray(f, dtype=float)
    n = f.size
    if n <= 1:
        return np.ones(n)
    from scipy.stats import rankdata
    r = rankdata(f, method="average")  # 1 = best (lowest f)
    return (n - r) / (n - 1)


def mutation_intensity(f_norm: np.ndarray, rho: float) -> np.ndarray:
    """CLONALG inverse-affinity law alpha = exp(-rho * f_norm)."""
    return np.exp(-rho * np.asarray(f_norm, dtype=float))


@dataclass
class OperatorStats:
    """Per-run counters reported in the experiment logs."""

    queries: int = 0
    failed_queries: int = 0
    proposals: int = 0
    compliant: int = 0
    projected: int = 0
    fallback_clones: int = 0
    prompt_tokens_est: int = 0
    completion_tokens_est: int = 0
    step_log: List[Dict[str, float]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "step_log"}
        d["compliance_rate"] = self.compliant / self.proposals if self.proposals else float("nan")
        return d


# ---------------------------------------------------------------------------
# Classical operator
# ---------------------------------------------------------------------------
class GaussianHypermutation:
    name = "gaussian"

    def __init__(self, rho: float = 3.0, sigma_max: float = 0.5):
        self.rho = rho
        self.sigma_max = sigma_max
        self.stats = OperatorStats()

    def reset(self):
        self.stats = OperatorStats()

    def __call__(self, parents: List[np.ndarray], f_parents: Sequence[float],
                 f_norm: np.ndarray, n_clones: int, ctx: Dict[str, Any],
                 rng: np.random.Generator) -> List[List[np.ndarray]]:
        lo, hi = ctx["lower"], ctx["upper"]
        alpha = mutation_intensity(f_norm, self.rho)
        out = []
        for x, a in zip(parents, alpha):
            sigma = a * self.sigma_max * (hi - lo)
            clones = [np.clip(x + sigma * rng.standard_normal(x.size), lo, hi) for _ in range(n_clones)]
            out.append(clones)
            for c in clones:
                self.stats.step_log.append({"alpha": float(a), "step": float(np.max(np.abs(c - x) / (hi - lo)))})
        return out


class RandomBudgetHypermutation:
    """Control for LLM-CLONALG: random clones inside the same affinity-scaled budget.

    Each clone changes k_i randomly chosen coordinates, each by a uniform amount in
    [-r_ij, r_ij], with k_i and r_i given by the same law as the LLM edit budget.
    The difference between LLM-CLONALG and this operator measures what the LLM adds
    beyond the budget and the projection.
    """

    name = "random-budget"

    def __init__(self, rho: float = 3.0, r_max: float = 0.5):
        self.rho = rho
        self.r_max = r_max
        self.stats = OperatorStats()

    def reset(self):
        self.stats = OperatorStats()

    def __call__(self, parents, f_parents, f_norm, n_clones, ctx, rng):
        lo, hi = ctx["lower"], ctx["upper"]
        d = lo.size
        alpha = mutation_intensity(f_norm, self.rho)
        out = []
        for x, a in zip(parents, alpha):
            radius = a * self.r_max * (hi - lo)
            k = max(1, int(math.ceil(a * d)))
            clones = []
            for _ in range(n_clones):
                idx = rng.choice(d, size=k, replace=False)
                c = x.copy()
                c[idx] += rng.uniform(-radius[idx], radius[idx])
                c = np.clip(c, lo, hi)
                clones.append(c)
                self.stats.step_log.append({"alpha": float(a), "step": float(np.max(np.abs(c - x) / (hi - lo)))})
            out.append(clones)
        return out


# ---------------------------------------------------------------------------
# LLM operator
# ---------------------------------------------------------------------------
SYSTEM_HYPERMUTATION = (
    "You are the hypermutation operator of a clonal selection algorithm (CLONALG) "
    "that minimizes an unknown black-box function. You receive candidate solutions "
    "(antibodies) with their objective values and propose mutated copies (clones). "
    "You never see the formula of the function, only evaluated points. "
    "Reply with a single JSON object and nothing else."
)


def _fmt_vec(x: np.ndarray, decimals: int) -> str:
    return "[" + ", ".join(f"{v:.{decimals}f}" for v in x) + "]"


def project_to_budget(parent: np.ndarray, clone: np.ndarray, radius: np.ndarray, k: int,
                      lower: np.ndarray, upper: np.ndarray, tol: float = 1e-12):
    """Project a proposed clone onto the edit budget around ``parent``.

    ``tol`` is the precision of the numbers shown to the LLM: a coordinate the
    model copies with that rounding (|change| <= tol) counts as unchanged and is
    reset to the parent's exact value. Returns (projected clone, was_compliant).
    """
    delta = clone - parent
    delta = np.where(np.abs(delta) <= tol, 0.0, delta)
    compliant = True
    over = np.abs(delta) > radius * (1 + 1e-9) + tol
    if np.any(over):
        compliant = False
        delta = np.clip(delta, -radius, radius)
    changed = np.flatnonzero(np.abs(delta) > tol)
    if changed.size > k:
        compliant = False
        rel = np.abs(delta[changed]) / radius[changed]
        keep = changed[np.argsort(-rel)[:k]]
        mask = np.zeros_like(delta, dtype=bool)
        mask[keep] = True
        delta = np.where(mask, delta, 0.0)
    out = np.clip(parent + delta, lower, upper)
    return out, compliant


class LLMHypermutation:
    """LLM-driven hypermutation with an affinity-dependent edit budget."""

    name = "llm"

    def __init__(self, llm: LLMClient, rho: float = 3.0, r_max: float = 0.5,
                 n_memory: int = 5, decimals: int = 4, batch_parents: bool = True,
                 affinity_budget: bool = True, enforce_budget: bool = True,
                 fixed_alpha: float = 0.5):
        self.llm = llm
        self.rho = rho
        self.r_max = r_max
        self.n_memory = n_memory
        self.decimals = decimals
        self.batch_parents = batch_parents
        self.affinity_budget = affinity_budget
        self.enforce_budget = enforce_budget
        self.fixed_alpha = fixed_alpha
        self.stats = OperatorStats()
        self._fallback = GaussianHypermutation(rho=rho, sigma_max=r_max / 2)

    def reset(self):
        self.stats = OperatorStats()
        self._fallback.reset()

    # -- prompt -----------------------------------------------------------
    def build_messages(self, parents, f_parents, alpha, n_clones, ctx):
        lo, hi = ctx["lower"], ctx["upper"]
        d = lo.size
        dec = self.decimals
        uniform_bounds = np.allclose(lo, lo[0]) and np.allclose(hi, hi[0])
        if uniform_bounds:
            bounds_txt = f"each in [{lo[0]:g}, {hi[0]:g}]"
        else:
            bounds_txt = "with bounds " + ", ".join(f"x{i}: [{a:g}, {b:g}]" for i, (a, b) in enumerate(zip(lo, hi)))
        lines = [
            f"Problem: minimize an unknown function f of {d} real variables, {bounds_txt}. Lower f is better.",
            f"Generation {ctx.get('generation', 0)}; function evaluations used: {ctx.get('evals', 0)} of {ctx.get('max_evals', '?')}.",
            "",
        ]
        if self.n_memory > 0:
            lines.append("Memory (best solutions found so far, best first):")
            for j, (xm, fm) in enumerate(ctx.get("memory", [])[: self.n_memory]):
                lines.append(f"{j + 1}. x={_fmt_vec(xm, dec)}, f={fm:.6g}")
            lines.append("")
        lines += [
            "Antibodies to hypermutate. Each one has an edit budget that is inversely "
            "proportional to its affinity: good antibodies get small, local edits and poor "
            "antibodies get large, exploratory edits.",
        ]
        meta_parents = []
        order = np.argsort(f_parents)
        rank = {int(i): r + 1 for r, i in enumerate(order)}
        for i, (x, fx, a) in enumerate(zip(parents, f_parents, alpha)):
            radius = a * self.r_max * (hi - lo)
            k = max(1, int(math.ceil(a * d)))
            rad_txt = f"{radius[0]:.{dec}f}" if uniform_bounds else _fmt_vec(radius, dec)
            lines.append(
                f"- id {i}: x={_fmt_vec(x, dec)}, f={fx:.6g}, rank {rank[i]} of {len(parents)}; "
                f"budget: change at most {k} of the {d} coordinates, each by at most {rad_txt}."
            )
            meta_parents.append({"id": i, "x": x.tolist(), "radius": radius.tolist(), "k": k})
        lines += [
            "",
            f"For each antibody, return {n_clones} distinct clones that respect its budget and that "
            "you expect to have a lower f than the parent. " + (
                "Use the memory to infer promising "
                "directions (for example, coordinates on which the best solutions agree, or a trend "
                "between good and poor points), but keep the clones of one antibody diverse."
                if self.n_memory > 0 else
                "Use the antibodies to infer promising directions (for example, a trend between "
                "good and poor points), but keep the clones of one antibody diverse."),
            f"Round every coordinate to {dec} decimals.",
            'Answer format: {"clones": {"0": [[x_1, ..., x_D], ...], "1": [...], ...}}',
        ]
        messages = [
            {"role": "system", "content": SYSTEM_HYPERMUTATION},
            {"role": "user", "content": "\n".join(lines)},
        ]
        meta = {"kind": "hypermutation", "parents": meta_parents, "n_clones": n_clones,
                "lower": lo.tolist(), "upper": hi.tolist()}
        return messages, meta

    # -- operator ---------------------------------------------------------
    def __call__(self, parents, f_parents, f_norm, n_clones, ctx, rng):
        lo, hi = ctx["lower"], ctx["upper"]
        d = lo.size
        if self.affinity_budget:
            alpha = mutation_intensity(f_norm, self.rho)
        else:  # ablation: same budget for every antibody
            alpha = np.full(len(parents), self.fixed_alpha)
        groups = [list(range(len(parents)))] if self.batch_parents else [[i] for i in range(len(parents))]
        out: List[List[np.ndarray]] = [[] for _ in parents]
        for gi, group in enumerate(groups):
            sub_p = [parents[i] for i in group]
            sub_f = [f_parents[i] for i in group]
            sub_a = alpha[group]
            messages, meta = self.build_messages(sub_p, sub_f, sub_a, n_clones, ctx)
            meta["call_key"] = f"{ctx.get('run_key', '')}/g{ctx.get('generation', 0)}/b{gi}"
            proposals: Dict[str, Any] = {}
            self.stats.queries += 1
            self.stats.prompt_tokens_est += approx_tokens(messages[0]["content"] + messages[1]["content"])
            try:
                text = self.llm.complete(messages, meta)
                self.stats.completion_tokens_est += approx_tokens(text)
                parsed = extract_json(text)
                proposals = parsed.get("clones", {}) if isinstance(parsed, dict) else {}
                if isinstance(proposals, list):  # tolerate a list ordered by id
                    proposals = {str(j): v for j, v in enumerate(proposals)}
            except LLMUnavailable:
                raise  # an outage is not a failure of the model: the run is repeated
            except Exception:
                self.stats.failed_queries += 1
                proposals = {}
            for local_id, i in enumerate(group):
                x = parents[i]
                a = sub_a[local_id]
                radius = a * self.r_max * (hi - lo)
                k = max(1, int(math.ceil(a * d)))
                raw = proposals.get(str(local_id), []) if isinstance(proposals, dict) else []
                clones: List[np.ndarray] = []
                for c in raw if isinstance(raw, list) else []:
                    if len(clones) >= n_clones:
                        break
                    try:
                        c = np.asarray(c, dtype=float).reshape(-1)
                    except Exception:
                        continue
                    if c.size != d or not np.all(np.isfinite(c)):
                        continue
                    self.stats.proposals += 1
                    # values in the prompt are rounded to `decimals`; copying a coordinate
                    # at that precision is not an edit
                    tol = 0.5 * 10.0 ** (-self.decimals) * (1 + 1e-6)
                    if self.enforce_budget:
                        c, ok = project_to_budget(x, c, radius, k, lo, hi, tol=tol)
                    else:
                        c = np.where(np.abs(c - x) <= tol, x, c)
                        ok = bool(np.all(np.abs(c - x) <= radius * (1 + 1e-9) + tol) and
                                  np.count_nonzero(np.abs(c - x) > tol) <= k)
                        c = np.clip(c, lo, hi)
                    self.stats.compliant += int(ok)
                    self.stats.projected += int(not ok)
                    if np.allclose(c, x, atol=0.0, rtol=0.0) or any(np.array_equal(c, o) for o in clones):
                        continue  # null or duplicate edit -> replaced by fallback below
                    clones.append(c)
                    self.stats.step_log.append({"alpha": float(a), "step": float(np.max(np.abs(c - x) / (hi - lo)))})
                missing = n_clones - len(clones)
                if missing > 0:  # parsing failure or too few valid clones
                    self.stats.fallback_clones += missing
                    fb = self._fallback([x], [f_parents[i]], np.array([f_norm[i]]), missing, ctx, rng)[0]
                    clones.extend(fb)
                out[i] = clones
        return out
