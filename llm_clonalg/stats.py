"""Statistics and LaTeX tables.

* Pairwise comparison per problem: two-sided Wilcoxon rank-sum
  (Mann-Whitney U) test between LLM-CLONALG and every other algorithm over
  independent runs, with Holm's correction over the comparisons of each
  problem. Symbols: '+' LLM-CLONALG significantly better, '-' significantly
  worse, '=' no significant difference (alpha = 0.05).
* Across problems: Friedman test on the mean errors, average ranks, and
  Holm post-hoc comparisons against the control (Derrac et al., 2011).
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as st

CONTROL = "LLM-CLONALG"
PENDING = r"\pending"   # LaTeX macro shown until the notebook fills a table


def runs_frame(runs: List[dict], task: str = "continuous") -> pd.DataFrame:
    rows = [r for r in runs if r.get("task") == task]
    df = pd.DataFrame(rows)
    return df


def holm(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, (m - r) * p[i])
        adj[i] = min(1.0, running)
    return adj


def pairwise_table(df: pd.DataFrame, control: str = CONTROL, alpha: float = 0.05,
                   value: str = "best_f") -> pd.DataFrame:
    """Per problem: mean, std, median of each algorithm and the test symbol vs control."""
    out = []
    for (dim, fid), g in df.groupby(["dim", "fid"]):
        algos = list(dict.fromkeys(g["algorithm"]))
        ctrl = g.loc[g["algorithm"] == control, value].to_numpy()
        others = [a for a in algos if a != control]
        pv = []
        for a in others:
            x = g.loc[g["algorithm"] == a, value].to_numpy()
            if len(ctrl) and len(x) and not (np.all(ctrl == ctrl[0]) and np.all(x == ctrl[0])):
                pv.append(st.mannwhitneyu(ctrl, x, alternative="two-sided").pvalue)
            else:
                pv.append(1.0)
        adj = dict(zip(others, holm(pv) if pv else []))
        for a in algos:
            x = g.loc[g["algorithm"] == a, value].to_numpy()
            sym = ""
            if a != control and len(ctrl):
                if adj[a] < alpha:
                    sym = "+" if np.median(ctrl) < np.median(x) else "-"
                else:
                    sym = "="
            out.append({"dim": dim, "fid": fid, "problem": g["problem"].iloc[0], "algorithm": a,
                        "n": len(x), "mean": np.mean(x), "std": np.std(x, ddof=1) if len(x) > 1 else 0.0,
                        "median": np.median(x), "p_holm": adj.get(a, np.nan), "symbol": sym})
    return pd.DataFrame(out)


def friedman(df: pd.DataFrame, control: str = CONTROL, value: str = "best_f"):
    """Friedman test over problems (blocks) with Holm post-hoc vs control."""
    piv = df.groupby(["dim", "fid", "algorithm"])[value].mean().unstack("algorithm").dropna()
    algos = list(piv.columns)
    k, nb = len(algos), len(piv)
    ranks = piv.rank(axis=1, method="average")
    avg = ranks.mean().sort_values()
    res = {"avg_ranks": avg, "n_blocks": nb, "k": k}
    if k >= 3 and nb >= 2:
        stat, p = st.friedmanchisquare(*[piv[a].to_numpy() for a in algos])
        res.update(chi2=stat, p=p)
    if control in algos and nb >= 2:
        se = math.sqrt(k * (k + 1) / (6.0 * nb))
        others = [a for a in algos if a != control]
        z = [(avg[a] - avg[control]) / se for a in others]
        pv = [2 * (1 - st.norm.cdf(abs(zz))) for zz in z]
        res["posthoc"] = pd.DataFrame({"algorithm": others, "z": z, "p": pv, "p_holm": holm(pv)})
    return res


def _fmt(v: float) -> str:
    if not np.isfinite(v):
        return "--"
    if v == 0:
        return "0"
    if abs(v) >= 1e4 or abs(v) < 1e-2:
        return f"{v:.2e}"
    return f"{v:.3g}" if abs(v) < 100 else f"{v:.1f}"


def latex_continuous_table(pt: Optional[pd.DataFrame], algorithms: Sequence[str], dim: int,
                           fids: Sequence[int], names: Dict[int, str], label: str,
                           caption: str) -> str:
    """Mean (std) error per function; best mean in bold; symbols vs control."""
    cols = "l" + "c" * len(algorithms)
    lines = [r"\begin{table*}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\scriptsize", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             "Function & " + " & ".join(algorithms) + r" \\", r"\midrule"]
    for fid in fids:
        cells = []
        sub = None if pt is None else pt[(pt["dim"] == dim) & (pt["fid"] == fid)]
        best = None
        if sub is not None and len(sub):
            best = sub["mean"].min()
        for a in algorithms:
            row = None if sub is None else sub[sub["algorithm"] == a]
            if row is None or not len(row):
                cells.append(PENDING)
                continue
            r = row.iloc[0]
            txt = f"{_fmt(r['mean'])} ({_fmt(r['std'])})"
            if best is not None and r["mean"] == best:
                txt = rf"\textbf{{{txt}}}"
            if r["symbol"]:
                txt += f" ${r['symbol']}$"
            cells.append(txt)
        lines.append(f"{names[fid]} & " + " & ".join(cells) + r" \\")
    if pt is not None:
        sub = pt[pt["dim"] == dim]
        wtl = []
        for a in algorithms:
            s = sub[sub["algorithm"] == a]["symbol"]
            wtl.append("--" if a == CONTROL or not len(s) else
                       f"{(s == '+').sum()}/{(s == '=').sum()}/{(s == '-').sum()}")
        lines += [r"\midrule", r"$+/=/-$ & " + " & ".join(wtl) + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def latex_friedman_table(fr: Optional[dict], algorithms: Sequence[str], label: str, caption: str) -> str:
    lines = [r"\begin{table}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{lcc}", r"\toprule", r"Algorithm & Average rank & $p_{\mathrm{Holm}}$ \\",
             r"\midrule"]
    for a in algorithms:
        if fr is None:
            lines.append(f"{a} & {PENDING} & {PENDING} \\\\")
            continue
        rank = fr["avg_ranks"].get(a, np.nan)
        p = "--"
        if "posthoc" in fr and a != CONTROL:
            ph = fr["posthoc"].set_index("algorithm")
            if a in ph.index:
                p = f"{ph.loc[a, 'p_holm']:.3g}"
        lines.append(f"{a} & {rank:.2f} & {p} \\\\")
    lines.append(r"\midrule")
    if fr is None or "chi2" not in fr:
        lines.append(rf"\multicolumn{{3}}{{l}}{{Friedman: {PENDING}}} \\")
    else:
        lines.append(rf"\multicolumn{{3}}{{l}}{{Friedman $\chi^2={fr['chi2']:.2f}$, $p={fr['p']:.3g}$, "
                     rf"{fr['n_blocks']} problems}} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def llm_usage_frame(runs: List[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        s = r.get("stats") or {}
        if "queries" not in s:
            continue
        rows.append({"task": r["task"], "algorithm": r["algorithm"],
                     "queries": s.get("queries_total", s.get("queries", 0)),
                     "failed": s.get("failed_queries", 0),
                     "proposals": s.get("proposals", 0),
                     "compliance": s.get("compliance_rate", np.nan),
                     "fallback": s.get("fallback_clones", 0),
                     "in_tok": s.get("prompt_tokens_est", 0),
                     "out_tok": s.get("completion_tokens_est", 0)})
    return pd.DataFrame(rows)


def latex_usage_table(usage: Optional[pd.DataFrame], algorithms: Sequence[str], label: str,
                      caption: str) -> str:
    lines = [r"\begin{table}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{llccccc}", r"\toprule",
             r"Task & Algorithm & Queries/run & Failed (\%) & Compliance (\%) & Fallback (\%) & Tokens/query \\",
             r"\midrule"]
    for task, algo in algorithms:
        g = None if usage is None else usage[(usage["task"] == task) & (usage["algorithm"] == algo)]
        if g is None or not len(g):
            lines.append(f"{task} & {algo} & " + " & ".join([PENDING] * 5) + r" \\")
            continue
        q = g["queries"].mean()
        failed = 100 * g["failed"].sum() / max(g["queries"].sum(), 1)
        comp = 100 * np.nanmean(g["compliance"]) if g["compliance"].notna().any() else np.nan
        fb = 100 * g["fallback"].sum() / max(g["proposals"].sum() + g["fallback"].sum(), 1)
        tok = (g["in_tok"].sum() + g["out_tok"].sum()) / max(g["queries"].sum(), 1)
        comp_txt = "--" if not np.isfinite(comp) else f"{comp:.1f}"
        lines.append(f"{task} & {algo} & {q:.1f} & {failed:.1f} & {comp_txt} & {fb:.1f} & {tok:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def latex_binpacking_table(runs: Optional[List[dict]], algorithms: Sequence[str], label: str,
                           caption: str, control: str = "LLM-CLONALG-code") -> str:
    lines = [r"\begin{table}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lccc}", r"\toprule",
             r"Algorithm & Train excess (\%) & Test excess (\%) & Test vs control \\", r"\midrule"]
    df = None if runs is None else pd.DataFrame([r for r in runs if r.get("task") == "binpacking"])
    ctrl = None
    if df is not None and len(df) and control in set(df["algorithm"]):
        ctrl = df.loc[df["algorithm"] == control, "test_f"].to_numpy()
    others = [a for a in algorithms if a != control and a not in ("BestFit", "FirstFit")]
    adj = {}
    if ctrl is not None:
        pv = []
        for a in others:
            x = df.loc[df["algorithm"] == a, "test_f"].to_numpy()
            pv.append(st.mannwhitneyu(ctrl, x).pvalue if len(x) else 1.0)
        adj = dict(zip(others, holm(pv)))
    for a in algorithms:
        g = None if df is None or not len(df) else df[df["algorithm"] == a]
        if g is None or not len(g):
            lines.append(f"{a} & {PENDING} & {PENDING} & {PENDING} \\\\")
            continue
        tr, te = g["train_f"].to_numpy(dtype=float), g["test_f"].to_numpy(dtype=float)
        sym = "--"
        if a in adj:
            x = te
            sym = ("+" if np.median(ctrl) < np.median(x) else "-") if adj[a] < 0.05 else "="
        if len(g) == 1:
            lines.append(f"{a} & {tr[0]:.2f} & {te[0]:.2f} & -- \\\\")
        else:
            lines.append(f"{a} & {tr.mean():.2f} ({tr.std(ddof=1):.2f}) & "
                         f"{te.mean():.2f} ({te.std(ddof=1):.2f}) & {sym} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


FUNCTION_NAMES = {1: "$f_1$ Sphere", 2: "$f_2$ Ellipsoid", 3: "$f_3$ Rastrigin",
                  8: "$f_8$ Rosenbrock", 10: "$f_{10}$ Rot. ellipsoid",
                  15: "$f_{15}$ Rot. Rastrigin", 17: "$f_{17}$ Schaffers F7",
                  19: "$f_{19}$ Griewank-Rosenbrock"}


def write_all_tables(runs: Optional[List[dict]], out_dir: str, cont_cfg, bp_cfg,
                     controls: Sequence[str] = ()) -> List[str]:
    """Write every LaTeX table of the paper (placeholders where data are missing).

    ``controls`` are reference algorithms without LLM (e.g., RANDOM-BUDGET, DE, CMA-ES)
    whose runs are in ``runs``; they enter the Holm correction and the Friedman test and
    get their own tables ``controls_d<D>.tex``.
    """
    os.makedirs(out_dir, exist_ok=True)
    written = []
    algos = list(cont_cfg.algorithms)
    order = ["LLM-CLONALG"] + [a for a in algos if a != "LLM-CLONALG"]
    controls = [a for a in controls if a not in order]
    df = runs_frame(runs or [], "continuous") if runs else pd.DataFrame()
    if len(df):
        df = df[df["algorithm"].isin(order + controls) & df["dim"].isin(list(cont_cfg.dims))
                & df["fid"].isin(list(cont_cfg.function_ids))]
    pt = pairwise_table(df) if len(df) else None
    for d in (cont_cfg.dims if controls else ()):
        name = os.path.join(out_dir, f"controls_d{d}.tex")
        with open(name, "w") as fh:
            fh.write(latex_continuous_table(
                pt, ["LLM-CLONALG"] + controls, d, list(cont_cfg.function_ids), FUNCTION_NAMES,
                f"tab:controls_d{d}",
                rf"Reference algorithms without LLM, $D={d}$: mean (standard deviation) of the error "
                rf"after {cont_cfg.max_evals} evaluations, {cont_cfg.runs} runs, with the same seeds. "
                r"Symbols as in Table~\ref{tab:cont_d" + str(d) + r"}."))
        written.append(name)
    for d in cont_cfg.dims:
        name = os.path.join(out_dir, f"continuous_d{d}.tex")
        with open(name, "w") as fh:
            fh.write(latex_continuous_table(
                pt, order, d, list(cont_cfg.function_ids), FUNCTION_NAMES, f"tab:cont_d{d}",
                rf"Mean (standard deviation) of the error $f(\mathbf{{x}}_{{best}})-f^*$ after "
                rf"{cont_cfg.max_evals} evaluations, $D={d}$, {cont_cfg.runs} runs. Symbols compare "
                r"each algorithm with LLM-CLONALG (Wilcoxon rank-sum, Holm over all comparisons of "
                r"the function, $\alpha=0.05$): "
                r"$+$ LLM-CLONALG better, $-$ worse, $=$ no significant difference."))
        written.append(name)
    fr = friedman(df) if len(df) else None
    name = os.path.join(out_dir, "friedman.tex")
    with open(name, "w") as fh:
        fh.write(latex_friedman_table(fr, order + controls, "tab:friedman",
                                      "Average Friedman ranks over all continuous problems and "
                                      "Holm-adjusted $p$-values against LLM-CLONALG."))
    written.append(name)
    usage = llm_usage_frame(runs) if runs else None
    pairs = [("continuous", a) for a in order if a in ("LLM-CLONALG", "LLM-CLONALG-fixed", "LLM-CLONALG-free", "LMEA")]
    pairs += [("binpacking", a) for a in bp_cfg.algorithms if a in ("LLM-CLONALG-code", "LMEA-code")]
    name = os.path.join(out_dir, "llm_usage.tex")
    with open(name, "w") as fh:
        fh.write(latex_usage_table(usage if usage is not None and len(usage) else None, pairs,
                                   "tab:usage", "LLM usage per run: queries, failed queries, "
                                   "budget compliance of the proposals, clones filled by the fallback "
                                   "operator, and mean tokens per query."))
    written.append(name)
    name = os.path.join(out_dir, "binpacking.tex")
    bp_algos = ["LLM-CLONALG-code"] + [a for a in bp_cfg.algorithms if a != "LLM-CLONALG-code"] + ["BestFit", "FirstFit"]
    with open(name, "w") as fh:
        fh.write(latex_binpacking_table(runs, bp_algos, "tab:binpacking",
                                        rf"Online bin packing (Weibull): excess bins over the L1 "
                                        rf"bound, mean (standard deviation) over {bp_cfg.runs} runs. "
                                        r"Training: " + f"{bp_cfg.train_instances} instances of "
                                        f"{bp_cfg.train_items} items; test: {bp_cfg.test_instances} "
                                        f"instances of {bp_cfg.test_items} items."))
    written.append(name)
    return written
