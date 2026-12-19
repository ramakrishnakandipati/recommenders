"""Matplotlib chart factory (static PNGs, light surface, validated categorical palette slots 1-4)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config.settings import ARMS

C = ["#257de0", "#f47230", "#00b894", "#ee7fac"]       # categorical slots 1,2,3,5 (blue, orange, aqua, magenta)
INK, MUTED, GRID, RED = "#191919", "#666666", "#e6e6e6", "#ec4647"
ARM_SHORT = ["Control", "All-Inclusive", "Budget Saver", "Adoption Nudge"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlelocation": "left", "legend.frameon": False,
})


def _save(fig, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def qini(path: Path, title: str, curves: Dict[str, Dict[str, np.ndarray]], stats: Dict[str, float]):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    cm = curves["model"]
    ax.plot(curves["oracle"]["x"], curves["oracle"]["gain"], color=MUTED, lw=1.6, ls="--")
    ax.plot(cm["x"], cm["gain"], color=C[0], lw=2.2)
    ax.plot([0, 1], [0, cm["gain"][-1]], color=INK, lw=1.2, ls=":")
    top = curves["oracle"]["gain"].max()
    ax.set_ylim(top=top * 1.16)
    ax.text(0.7, top * 1.03, "Oracle (true CATE)", color=MUTED, ha="center", va="bottom")
    i = len(cm["x"]) // 3
    ax.text(cm["x"][i], cm["gain"][i] + 0.0004, "Causal forest", color=C[0], ha="center", va="bottom", fontweight="bold")
    ax.text(0.62, 0.62 * cm["gain"][-1] - 0.0006, "Random targeting", color=INK, ha="left", va="top")
    ax.set_xlabel("Fraction of accounts treated (ranked by predicted uplift)")
    ax.set_ylabel("Cumulative IPW uplift gain")
    ax.set_title(title)
    ax.text(0.02, 0.97, f"AUUC {stats['auuc']:.4f}   Qini coeff {stats['qini_coefficient']:.4f}\n"
            f"vs oracle {stats.get('qini_vs_oracle', float('nan')):.2f}", transform=ax.transAxes, va="top", color=MUTED)
    return _save(fig, path)


def cate_by_segment(path: Path, values: Dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    allv = np.concatenate(list(values.values()))
    bins = np.linspace(np.quantile(allv, 0.005), np.quantile(allv, 0.995), 50)
    for (seg, v), col in zip(values.items(), C):
        ax.hist(v, bins=bins, histtype="step", lw=2.0, color=col, density=True, label=f"{seg} (mean {v.mean():+.2f})")
    ax.axvline(0, color=RED, lw=1.4)
    ax.text(0, ax.get_ylim()[1] * 0.97, "  Sure Things <= 0", color=RED, va="top")
    ax.set_xlabel("Composite uplift value  w3*tau_NDR + w2*tau_adopt")
    ax.set_ylabel("Density")
    ax.set_title("Predicted CATE by company segment")
    ax.legend(loc="upper right")
    return _save(fig, path)


def threshold_curve(path: Path, rows: Sequence[dict]):
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    th = np.array([r["threshold"] for r in rows])
    for key, col, lab in (("suppressed_share_pct", C[0], "Accounts with discount suppressed"),
                          ("positive_uplift_captured_pct", C[1], "True positive uplift still captured"),
                          ("harmful_avoided_pct", C[2], "Sure Things correctly suppressed")):
        y = np.array([r[key] for r in rows])
        ax.plot(th, y, color=col, lw=2.2)
        ax.text(th[-1], y[-1], "  " + lab, color=INK, va="center", fontsize=9)
    ax.axvline(0, color=RED, lw=1.2, ls="--")
    ax.text(0, 3, " default rule: suppress if value <= 0", color=RED, fontsize=9)
    ax.set_xlim(th[0], th[-1] + (th[-1] - th[0]) * 0.75)
    ax.set_xlabel("Suppression threshold on predicted uplift value")
    ax.set_ylabel("Percent")
    ax.set_title("Persuadables vs Sure Things: suppression trade-off")
    return _save(fig, path)


def regret(path: Path, series: Dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    order = ["random", "epsilon_greedy", "linucb", "neural_ts"]
    names = {"random": "Random", "epsilon_greedy": "Epsilon-greedy", "linucb": "LinUCB", "neural_ts": "Neural-TS"}
    cols = {"random": MUTED, "epsilon_greedy": C[3], "linucb": C[0], "neural_ts": C[1]}
    for k in order:
        if k in series:
            y = series[k]
            x = np.arange(1, len(y) + 1)
            ax.plot(x, y, color=cols[k], lw=2.2)
            ax.text(x[-1], y[-1], f"  {names[k]} {y[-1]:,.0f}", color=INK, va="center")
    ax.set_xlim(right=len(next(iter(series.values()))) * 1.22)
    ax.set_xlabel("Round (cold start)")
    ax.set_ylabel("Cumulative regret (reward units)")
    ax.set_title("Bandit cumulative regret vs oracle")
    return _save(fig, path)


def arm_probabilities(path: Path, groups: Dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    names = list(groups)
    left = np.zeros(len(names))
    for a in range(4):
        v = np.array([groups[g][a] for g in names])
        ax.barh(names, v, left=left, color=C[a], edgecolor="white", linewidth=2, label=ARM_SHORT[a], height=0.6)
        for i, (l, w) in enumerate(zip(left, v)):
            if w > 0.07:
                ax.text(l + w / 2, i, f"{w:.0%}", ha="center", va="center", color="white" if a in (0,) else INK, fontsize=9)
        left += v
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean Thompson selection probability")
    ax.set_title("NBA arm selection probabilities by segment")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def ucb_sparse_dense(path: Path, stats: Dict[str, Dict[str, np.ndarray]], alpha: float):
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    x = np.arange(4)
    for j, (grp, col) in enumerate((("Dense telemetry", C[0]), ("Sparse telemetry", C[1]))):
        m, s = stats[grp]["mean"], stats[grp]["std"]
        off = (j - 0.5) * 0.3
        ax.errorbar(x + off, m, yerr=alpha * s, fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4, ms=7,
                    mec="white", label=grp)
    ax.set_xticks(x, ARM_SHORT)
    ax.set_ylabel(f"Predicted reward  (mean +/- {alpha:g} posterior sd)")
    ax.set_title("Exploration width: sparse vs dense telemetry accounts")
    ax.legend(loc="upper left")
    return _save(fig, path)


def ope_estimators(path: Path, rows: Sequence[dict]):
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    names = [r["policy"] for r in rows]
    x = np.arange(len(names))
    w = 0.26
    for j, (key, col, lab) in enumerate((("ips", C[0], "IPS"), ("snips", C[1], "SNIPS"), ("dr", C[2], "Doubly Robust"))):
        v = np.array([r[key] for r in rows])
        lo = v - np.array([r[key + "_lo"] for r in rows])
        hi = np.array([r[key + "_hi"] for r in rows]) - v
        ax.bar(x + (j - 1) * w, v, w * 0.92, color=col, label=lab, edgecolor="white", linewidth=1.5)
        ax.errorbar(x + (j - 1) * w, v, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.1, capsize=2)
    ax.scatter(x, [r["true_value"] for r in rows], marker="D", s=46, color=INK, zorder=5, label="True value (oracle)")
    ax.set_xticks(x, names, rotation=25, ha="right")
    ax.set_ylabel("Policy value (composite reward / event)")
    ax.set_title("Off-policy value estimates with 95% bootstrap CI")
    ax.legend(ncol=4, loc="upper left", fontsize=9)
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def margin_audit(path: Path, margins: Dict[str, np.ndarray], floor: float):
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    bins = np.linspace(0.10, 0.36, 40)
    for a, col in zip(range(4), C):
        ax.hist(margins[ARMS[a]], bins=bins, histtype="step", lw=2.0, color=col, density=True, label=ARM_SHORT[a])
    ax.axvline(floor, color=RED, lw=1.6, ls="--")
    ax.text(floor + 0.002, ax.get_ylim()[1] * 0.95, f"Margin floor {floor:.0%}", color=RED, va="top")
    ax.set_xlabel("Realised net margin % after opaque bundle discount")
    ax.set_ylabel("Density")
    ax.set_title("Margin-floor audit by arm (logged bookings)")
    ax.legend(loc="upper right")
    return _save(fig, path)


def latency(path: Path, stages: Dict[str, float], total_p95: float):
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    names = list(stages)
    vals = [stages[k] for k in names]
    ax.barh(names, vals, color=C[0], height=0.55)
    for i, v in enumerate(vals):
        ax.text(v, i, f"  {v:.1f} ms", va="center")
    ax.invert_yaxis()
    ax.set_xlabel("Mean latency (ms)")
    ax.set_title(f"Recommendation latency breakdown (end-to-end p95 {total_p95:.0f} ms)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.25)
    return _save(fig, path)
