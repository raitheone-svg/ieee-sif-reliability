"""Publication-quality figures (PNG 300 dpi + PDF)."""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 120})


def _save(fig, path_noext):
    os.makedirs(os.path.dirname(path_noext), exist_ok=True)
    fig.savefig(path_noext + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(path_noext + ".pdf", bbox_inches="tight")
    plt.close(fig)


def fig_main_availability(labels, means, stds, path_noext):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=4, color="#4C78A8")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("End-to-end availability A")
    ax.set_title("Closed-loop availability by method (mean ± SD)")
    lo = min(means) - max(stds) - 0.01
    ax.set_ylim(max(0.0, lo), 1.0)
    _save(fig, path_noext)


def fig_gap(tau, A, F1, i_f1, i_A, path_noext):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(tau, A, label="Availability A(τ)", color="#4C78A8")
    ax.plot(tau, F1, label="F1(τ)", color="#E45756", ls="--")
    ax.axvline(tau[i_f1], color="#E45756", ls=":", lw=1)
    ax.axvline(tau[i_A], color="#4C78A8", ls=":", lw=1)
    ax.fill_between(tau, A, where=None, alpha=0)
    ax.annotate("τ_F1", (tau[i_f1], F1[i_f1]), color="#E45756")
    ax.annotate("τ_A", (tau[i_A], A[i_A]), color="#4C78A8")
    ax.set_xlabel("Detector threshold τ")
    ax.set_ylabel("Availability / F1")
    ax.set_title("Accuracy–availability gap: τ_F1 ≠ τ_A")
    ax.legend(loc="lower left")
    _save(fig, path_noext)


def fig_sensitivity(xvals, series: dict, xlabel, path_noext, title):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for name, (y, yerr) in series.items():
        ax.errorbar(xvals, y, yerr=yerr, marker="o", capsize=3, label=name)
    ax.set_xlabel(xlabel); ax.set_ylabel("End-to-end availability A")
    ax.set_title(title); ax.legend()
    _save(fig, path_noext)


def fig_ablation(labels, deltas, path_noext):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    x = np.arange(len(labels))
    colors = ["#4C78A8" if d >= 0 else "#E45756" for d in deltas]
    ax.bar(x, deltas, color=colors)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Δ availability vs full")
    ax.set_title("Ablation: availability change when a component is removed")
    _save(fig, path_noext)
