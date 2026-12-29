"""Multi-model study: does the behavior of LLM-CLONALG depend on the language model?

One folder per model holds the runs of profile "models"; one more folder holds the
controls without LLM (profile "models-controls"). Run r of every algorithm starts from the
same initial population, so all tests are paired by run.

Analysis plan, fixed before any LLM run of the study:

1. Per function, LLM-CLONALG with each model against RANDOM-BUDGET and, separately,
   against CLONALG: two-sided Wilcoxon signed-rank test, Holm over the models of that
   function, alpha = 0.05. Effect size: Vargha-Delaney A (probability that a run with the
   model ends with a lower error; 0.5 means no difference).
2. Per function, differences among the models: Friedman test blocked by run, then
   all pairs of models with the signed-rank test and Holm over the pairs.
3. Behavior: budget compliance, fallback clones, failed queries, share of clones that
   improve on their parent, tokens, and latency.
"""
from __future__ import annotations

import itertools
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats as st

from .experiment import load_runs, make_configs
from .llm import NRP_MODELS
from .stats import FUNCTION_NAMES, _fmt, holm

LABELS = {"gpt-oss": "gpt-oss-120b", "qwen": "Qwen3.8-Flash-Next", "gemma": "Gemma 4 31B",
          "deepseek": "DeepSeek V4.1 Flash"}
CONTROLS = ["RANDOM-BUDGET", "CLONALG"]


def check_model(client) -> str:
    """Send one real hypermutation prompt and summarize how the model answered."""
    from .benchmarks import make_problem
    from .operators import LLMHypermutation, rank_affinity

    prob = make_problem(1, 10, instance=99)  # not a problem of the study
    rng = np.random.default_rng(0)
    xs = sorted((rng.uniform(prob.lower, prob.upper) for _ in range(5)), key=prob)
    f = [float(prob(x)) for x in xs]
    op = LLMHypermutation(client)
    op(xs, f, rank_affinity(f), 4, {"lower": prob.lower, "upper": prob.upper, "generation": 1,
                                    "evals": 10, "max_evals": 1000, "run_key": "check",
                                    "memory": list(zip(xs, f))}, rng)
    s, u = op.stats, client.usage
    return (f"{client.model}: check: valid clones {s.proposals}/20, within budget {s.compliant}, "
            f"fallback {s.fallback_clones}, tokens in/out {u.prompt_tokens}/{u.completion_tokens}, "
            f"{client.latencies[-1]:.0f} s")


def a12(a, b) -> float:
    """Probability that a value of ``a`` is lower (better) than one of ``b``; ties count half."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float(np.mean((a < b) + 0.5 * (a == b)))


def signed_rank(a, b) -> float:
    d = np.asarray(a) - np.asarray(b)
    return 1.0 if np.all(d == 0) else float(st.wilcoxon(a, b).pvalue)


def _errors(runs: List[dict], fid: int, algorithm: str, n: int, who: str) -> np.ndarray:
    d = {r["run"]: r["best_f"] for r in runs if r["fid"] == fid and r["algorithm"] == algorithm}
    if sorted(d) != list(range(n)):
        raise ValueError(f"{who}: f{fid} has {len(d)} of {n} runs; the tests need all of them")
    return np.array([d[i] for i in range(n)])


def analyze(root: str, controls: str) -> Dict[str, pd.DataFrame]:
    cfg, _ = make_configs("models")
    models = [m for m in NRP_MODELS if os.path.exists(os.path.join(root, m, "runs.jsonl"))]
    if len(models) < 2:
        raise ValueError(f"need the runs of at least two models in {root}")
    runs = {m: load_runs(os.path.join(root, m, "runs.jsonl")) for m in models}
    ctrl = load_runs(os.path.join(controls, "runs.jsonl"))
    err, versus, among, pairs = [], [], [], []
    for fid in cfg.function_ids:
        e = {m: _errors(runs[m], fid, "LLM-CLONALG", cfg.runs, m) for m in models}
        c = {a: _errors(ctrl, fid, a, cfg.runs, a) for a in CONTROLS}
        for name, x in {**e, **c}.items():
            err.append({"fid": fid, "method": name, "mean": x.mean(), "std": x.std(ddof=1),
                        "median": np.median(x)})
        for a in CONTROLS:
            p = holm([signed_rank(e[m], c[a]) for m in models])
            for m, pv in zip(models, p):
                eff = a12(e[m], c[a])
                better = np.median(e[m] - c[a]) < 0
                versus.append({"fid": fid, "model": m, "control": a, "p_holm": pv, "a12": eff,
                               "symbol": "=" if pv >= 0.05 else ("+" if better else "-")})
        if len(models) >= 3:
            chi2, p = st.friedmanchisquare(*[e[m] for m in models])
            among.append({"fid": fid, "chi2": chi2, "p": p})
        combos = list(itertools.combinations(models, 2))
        for (m1, m2), pv in zip(combos, holm([signed_rank(e[x], e[y]) for x, y in combos])):
            pairs.append({"fid": fid, "a": m1, "b": m2, "p_holm": pv, "a12": a12(e[m1], e[m2])})
    behavior = []
    for m in models:
        s = pd.DataFrame([r["stats"] for r in runs[m]])
        calls = pd.DataFrame(load_runs(os.path.join(root, m, "calls.jsonl")))
        row = {"model": m, "compliance": 100 * s["compliant"].sum() / s["proposals"].sum(),
               "fallback": 100 * s["fallback_clones"].sum() / s["clones_evaluated"].sum(),
               "failed": 100 * s["failed_queries"].sum() / s["queries"].sum(),
               "improving": 100 * s["clones_improving"].sum() / s["clones_evaluated"].sum()}
        if len(calls):
            calls = calls[calls["call_key"].fillna("").str.startswith("cont/")]
            row.update(tokens_in=calls["prompt_tokens"].median(),
                       tokens_out=calls["completion_tokens"].median(),
                       seconds=calls["seconds"].median(),
                       truncated=100 * (calls["finish_reason"] == "length").mean(),
                       served=", ".join(sorted(calls["served_model"].dropna().unique())))
        behavior.append(row)
    for a in CONTROLS:
        s = pd.DataFrame([r["stats"] for r in ctrl if r["algorithm"] == a])
        behavior.append({"model": a, "improving": 100 * s["clones_improving"].sum()
                         / s["clones_evaluated"].sum()})
    return {"errors": pd.DataFrame(err), "versus": pd.DataFrame(versus),
            "among": pd.DataFrame(among), "pairs": pd.DataFrame(pairs),
            "behavior": pd.DataFrame(behavior), "models": models}


def _tex_errors(r) -> str:
    models, e = r["models"], r["errors"].set_index(["fid", "method"])
    v = r["versus"].set_index(["fid", "model", "control"])
    cols = models + CONTROLS
    out = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
           "Function & " + " & ".join(LABELS.get(c, c) for c in cols) + r" \\", r"\midrule"]
    for fid in dict.fromkeys(r["errors"]["fid"]):
        best = min(e.loc[(fid, c), "mean"] for c in cols)
        cells = []
        for c in cols:
            row = e.loc[(fid, c)]
            t = f"{_fmt(row['mean'])} ({_fmt(row['std'])})"
            if row["mean"] == best:
                t = rf"\textbf{{{t}}}"
            if c in models:
                t += " $" + "/".join(v.loc[(fid, c, k), "symbol"] for k in CONTROLS) + "$"
            cells.append(t)
        out.append(f"{FUNCTION_NAMES[fid]} & " + " & ".join(cells) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def _tex_behavior(r) -> str:
    def num(x, fmt):
        return "--" if x is None or not np.isfinite(x) else format(x, fmt)
    out = [r"\begin{tabular}{lcccccc}", r"\toprule",
           r"Operator & Compl. & Improv. & Fallback & Failed & Tokens & Time \\",
           r" & (\%) & (\%) & (\%) & (\%) & (in/out) & (s) \\", r"\midrule"]
    for row in r["behavior"].to_dict("records"):
        g = lambda k: row.get(k, np.nan)  # noqa: E731
        out.append(f"{LABELS.get(row['model'], row['model'])} & {num(g('compliance'), '.1f')} & "
                   f"{num(g('improving'), '.1f')} & {num(g('fallback'), '.1f')} & "
                   f"{num(g('failed'), '.1f')} & {num(g('tokens_in'), '.0f')}/"
                   f"{num(g('tokens_out'), '.0f')} & {num(g('seconds'), '.0f')} \\\\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def _figure(root: str, controls: str, models: List[str], path: str) -> None:
    from .plotting import _plt
    plt = _plt()
    cfg, _ = make_configs("models")
    # Color-blind-safe hues; controls in gray, told apart by line style.
    style = dict(zip(NRP_MODELS, ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]))
    series = [(LABELS.get(m, m), load_runs(os.path.join(root, m, "runs.jsonl")), "LLM-CLONALG",
               style[m], "-") for m in models]
    ctrl = load_runs(os.path.join(controls, "runs.jsonl"))
    series += [(a, ctrl, a, "#555555", ls) for a, ls in zip(CONTROLS, ("--", ":"))]
    fig, axes = plt.subplots(1, len(cfg.function_ids), figsize=(7.16, 1.9))
    for ax, fid in zip(axes, cfg.function_ids):
        for label, runs, algo, color, ls in series:
            cs = [r["curve"] for r in runs if r["fid"] == fid and r["algorithm"] == algo]
            ax.plot([x for x, _ in cs[0]], np.median([[y for _, y in c] for c in cs], axis=0),
                    color=color, ls=ls, lw=1.2, label=label)
        ax.set_yscale("log")
        ax.set_title(FUNCTION_NAMES[fid], fontsize=8)
        ax.set_xlabel("evaluations")
    axes[0].set_ylabel("median error")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, fontsize=7,
               columnspacing=1.0, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_report(root: str, controls: str, out: str) -> str:
    os.makedirs(out, exist_ok=True)
    r = analyze(root, controls)
    for k in ("errors", "versus", "among", "pairs", "behavior"):
        r[k].to_csv(os.path.join(out, f"{k}.csv"), index=False)
    for name, text in (("errors", _tex_errors(r)), ("behavior", _tex_behavior(r))):
        with open(os.path.join(out, f"{name}.tex"), "w") as fh:
            fh.write(text)
    _figure(root, controls, r["models"], os.path.join(out, "convergence_models.pdf"))
    return "\n\n".join(f"{k}\n{r[k].to_string(index=False)}"
                       for k in ("errors", "versus", "among", "pairs", "behavior"))
