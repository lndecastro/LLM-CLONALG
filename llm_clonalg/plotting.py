"""Figures of the paper (matplotlib, PDF output)."""
from __future__ import annotations

import os
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

# Fixed colors per algorithm so every figure uses the same mapping.
COLORS = {"LLM-CLONALG": "#1f5fa8", "LLM-CLONALG-fixed": "#6fa8dc", "LLM-CLONALG-free": "#9fc5e8",
          "CLONALG": "#d9822b", "GA": "#5b8c3a", "LMEA": "#9b4f96",
          "LLM-CLONALG-code": "#1f5fa8", "LMEA-code": "#9b4f96", "CLONALG-param": "#d9822b",
          "GA-param": "#5b8c3a"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    return plt


def convergence(runs: List[dict], fids: Sequence[int], dim: int, path: str,
                algorithms: Optional[Sequence[str]] = None, names=None):
    """Median best-so-far error versus evaluations, with interquartile band."""
    plt = _plt()
    df = pd.DataFrame([r for r in runs if r.get("task") == "continuous" and r["dim"] == dim])
    algorithms = algorithms or list(dict.fromkeys(df["algorithm"]))
    n = len(fids)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.16, 1.8 * rows), squeeze=False)
    for ax, fid in zip(axes.flat, fids):
        for a in algorithms:
            g = df[(df["fid"] == fid) & (df["algorithm"] == a)]
            if not len(g):
                continue
            curves = np.array([[v for _, v in r] for r in g["curve"]])
            ev = np.array([e for e, _ in g["curve"].iloc[0]])
            med = np.median(curves, axis=0)
            q1, q3 = np.percentile(curves, [25, 75], axis=0)
            ax.plot(ev, med, color=COLORS.get(a), lw=1.2, label=a)
            ax.fill_between(ev, q1, q3, color=COLORS.get(a), alpha=0.15, lw=0)
        ax.set_yscale("log")
        ax.set_title(names[fid] if names else f"f{fid}", fontsize=8)
        ax.set_xlabel("evaluations")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes[0, 0].set_ylabel("error (median, IQR)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def budget_law(runs: List[dict], path: str,
               algorithms: Sequence[str] = ("CLONALG", "LLM-CLONALG", "LLM-CLONALG-fixed")):
    """Edit size versus mutation intensity alpha (the inverse-affinity law)."""
    plt = _plt()
    present = [a for a in algorithms
               if any(r.get("algorithm") == a and r.get("step_log") for r in runs)]
    fig, axes = plt.subplots(1, max(len(present), 1), figsize=(7.16, 2.0), squeeze=False, sharey=True)
    for ax, a in zip(axes.flat, present):
        logs = [s for r in runs if r.get("algorithm") == a and r.get("task") == "continuous"
                for s in r.get("step_log", [])]
        al = np.array([s["alpha"] for s in logs])
        stp = np.array([s["step"] for s in logs])
        ax.scatter(al, stp, s=2, alpha=0.2, color=COLORS.get(a), rasterized=True)
        bins = np.linspace(al.min(), al.max() + 1e-9, 11) if len(al) else []
        if len(al):
            idx = np.digitize(al, bins)
            xs = [al[idx == i].mean() for i in range(1, len(bins)) if np.any(idx == i)]
            ys = [np.median(stp[idx == i]) for i in range(1, len(bins)) if np.any(idx == i)]
            ax.plot(xs, ys, color="k", lw=1)
        ax.set_title(a, fontsize=8)
        ax.set_xlabel(r"mutation intensity $\alpha$")
    axes[0, 0].set_ylabel("max. coordinate change / range")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def binpacking_box(runs: List[dict], path: str, algorithms: Sequence[str]):
    plt = _plt()
    df = pd.DataFrame([r for r in runs if r.get("task") == "binpacking"])
    data, labels = [], []
    for a in algorithms:
        g = df[df["algorithm"] == a]
        if len(g):
            data.append(g["test_f"].astype(float).to_numpy())
            labels.append(a)
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6)
    for patch, a in zip(bp["boxes"], labels):
        patch.set_facecolor(COLORS.get(a, "#999999"))
        patch.set_alpha(0.6)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("test excess bins (%)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
