"""
plot_results.py

Generate the simulation plots from outputs/sim_*.csv.

Plots produced (saved to outputs/):
  1. peak_hit_grid.png      — peak hit rate, rows = (Case, method), cols = (N,T)
  2. mse_vs_N.png            — MSE × T vs N for joint break Case D
  3. dgp_E_null.png          — histogram of eta_hat for Case E
  4. vanishing_rate.png      — MSE × T vs 1/eps^2 (vanishing-break scaling)

Run:
    .venv/bin/python src/plot_results.py
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUTPUT_DIR = "outputs"


def load_csv(path: str) -> list[dict]:
    import csv
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            r["N"] = int(r["N"])
            r["T"] = int(r["T"])
            r["eps"] = float(r["eps"])
            r["rep"] = int(r["rep"])
            r["eta_true"] = float(r["eta_true"])
            r["eta_hat"] = float(r["eta_hat"])
            r["abs_err"] = float(r["abs_err"])
            rows.append(r)
    return rows


def peak_hit_grid(rows: list[dict], out_path: str, tol_obs: int = 4):
    """Heatmap: rows = (Case, method), cols = (N, T, eps).

    Each cell is the fraction of reps with |eta_hat - eta_true|*T <= tol_obs.
    """
    dgps = sorted({r["dgp"] for r in rows})
    methods = ["qmle", "lam", "var"]
    NTs = sorted({(r["N"], r["T"], r["eps"]) for r in rows})

    M = np.zeros((len(dgps) * len(methods), len(NTs)))
    row_labels = []
    for i, dgp in enumerate(dgps):
        for j, m in enumerate(methods):
            row_labels.append(f"{dgp}/{m}")
            for c, (N, T, eps) in enumerate(NTs):
                bucket = [r for r in rows
                          if r["dgp"] == dgp and r["method"] == m
                          and r["N"] == N and r["T"] == T and r["eps"] == eps]
                if not bucket:
                    M[i * len(methods) + j, c] = np.nan
                    continue
                hits = sum(1 for r in bucket
                           if r["abs_err"] * r["T"] <= tol_obs)
                M[i * len(methods) + j, c] = hits / len(bucket)

    col_labels = [f"N={N},T={T},ε={eps:.2f}" for (N, T, eps) in NTs]
    fig, ax = plt.subplots(figsize=(0.6 * len(NTs) + 3,
                                    0.35 * len(row_labels) + 1.5))
    im = ax.imshow(M, aspect="auto", vmin=0, vmax=1, cmap="RdYlGn")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_title(f"Peak hit rate (|η̂ − η|·T ≤ {tol_obs})")
    fig.colorbar(im, ax=ax, fraction=0.025)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.2f}",
                        ha="center", va="center", fontsize=6,
                        color="black" if M[i, j] > 0.5 else "white")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def mse_by_N(rows: list[dict], out_path: str, dgp: str = "D",
             eps: float = 1.0):
    """MSE × T vs N for one Case/eps, comparing methods."""
    methods = ["qmle", "lam", "var"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in methods:
        Ns = sorted({r["N"] for r in rows
                     if r["dgp"] == dgp and r["method"] == m and r["eps"] == eps})
        ys = []
        for N in Ns:
            bucket = [r for r in rows
                      if r["dgp"] == dgp and r["method"] == m
                      and r["N"] == N and r["eps"] == eps]
            mse_T = np.mean([(r["abs_err"]) ** 2 * r["T"] for r in bucket])
            ys.append(mse_T)
        ax.plot(Ns, ys, "-o", label=m)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N (cross-section size)")
    ax.set_ylabel(r"$T \cdot \mathbb{E}[(\hat\eta - \eta)^2]$")
    ax.set_title(f"Case {dgp}, ε={eps:.2f}: localization MSE × T vs N")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def dgp_E_histogram(rows: list[dict], out_path: str):
    """Histogram of eta_hat for Case E across all (N, T, methods)."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, m in zip(axes, ["qmle", "lam", "var"]):
        eta_hats = [r["eta_hat"] for r in rows
                    if r["dgp"] == "E" and r["method"] == m]
        ax.hist(eta_hats, bins=20, range=(0, 1), color="gray",
                edgecolor="black", alpha=0.7)
        ax.axvline(0.4, color="red", linestyle="--",
                   label="η_true = 0.4 (no break)")
        ax.set_title(f"Case E (Ω unchanged) — {m}")
        ax.set_xlabel("η̂")
        ax.set_xlim(0, 1)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def vanishing_rate_plot(rows: list[dict], out_path: str, dgp: str = "D"):
    """MSE × T vs 1/eps^2 for varying eps (vanishing-break regime)."""
    methods = ["qmle", "lam", "var"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in methods:
        bucket_by_eps = defaultdict(list)
        for r in rows:
            if r["dgp"] == dgp and r["method"] == m:
                bucket_by_eps[r["eps"]].append((r["abs_err"]) ** 2 * r["T"])
        eps_list = sorted(bucket_by_eps)
        if not eps_list:
            continue
        ys = [np.mean(bucket_by_eps[e]) for e in eps_list]
        xs = [1.0 / (e * e) for e in eps_list]
        ax.plot(xs, ys, "-o", label=m)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$1/\varepsilon^2$  (inverse squared break magnitude)")
    ax.set_ylabel(r"$T \cdot \mathbb{E}[(\hat\eta - \eta)^2]$")
    ax.set_title(f"Case {dgp}: localization MSE × T vs 1/ε²")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def multi_cp_plot(rows: list[dict], out_path: str, etas: list[float]):
    """For each method: bar chart of (n_detected) histogram + mean
    matched distance per CP."""
    methods = sorted({r["method"] for r in rows})
    m = len(etas)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    # Left: histogram of n_detected by method
    ax = axes[0]
    width = 0.25
    n_vals = list(range(0, 8))
    for i, m_name in enumerate(methods):
        counts = [0] * len(n_vals)
        bucket = [int(r["n_detected"]) for r in rows if r["method"] == m_name]
        for c in bucket:
            if c < len(n_vals):
                counts[c] += 1
            else:
                counts[-1] += 1  # cap at right edge
        x = np.array(n_vals) + (i - 1) * width
        ax.bar(x, counts, width, label=m_name)
    ax.axvline(m, color="red", linestyle="--", alpha=0.7,
               label=f"true m = {m}")
    ax.set_xlabel("number of detected CPs")
    ax.set_ylabel("rep count")
    ax.set_xticks(n_vals)
    ax.set_title(f"Binary segmentation: n_detected vs true ({m})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Right: localization MSE per CP (only matched reps)
    ax = axes[1]
    x_pos = np.arange(m)
    bw = 0.25
    for i, m_name in enumerate(methods):
        means = []
        for j in range(m):
            dists = [int(r[f"dist_cp{j+1}"]) for r in rows
                     if r["method"] == m_name
                     and int(r[f"dist_cp{j+1}"]) >= 0]
            means.append(np.mean(dists) if dists else np.nan)
        ax.bar(x_pos + (i - 1) * bw, means, bw, label=m_name)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"CP {j+1} (η={etas[j]:.2f})" for j in range(m)])
    ax.set_ylabel("mean distance (in obs) to nearest detected CP")
    ax.set_title("Localization accuracy per true CP")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standard", type=str,
                    default=f"{OUTPUT_DIR}/sim_standard.csv")
    ap.add_argument("--vanishing", type=str,
                    default=f"{OUTPUT_DIR}/sim_vanishing.csv")
    ap.add_argument("--multicp", type=str,
                    default=f"{OUTPUT_DIR}/sim_multicp.csv")
    ap.add_argument("--multicp-etas", type=str, default="0.3,0.7")
    args = ap.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if os.path.exists(args.standard):
        rows = load_csv(args.standard)
        peak_hit_grid(rows, f"{OUTPUT_DIR}/peak_hit_grid.png")
        mse_by_N(rows, f"{OUTPUT_DIR}/mse_vs_N.png", dgp="D", eps=1.0)
        dgp_E_histogram(rows, f"{OUTPUT_DIR}/dgp_E_null.png")
    else:
        print(f"Standard CSV not found: {args.standard}")

    if os.path.exists(args.vanishing):
        rows_v = load_csv(args.vanishing)
        vanishing_rate_plot(rows_v, f"{OUTPUT_DIR}/vanishing_rate.png")
    else:
        print(f"Vanishing CSV not found: {args.vanishing}")

    if os.path.exists(args.multicp):
        # Multi-CP CSV has its own columns; load with csv.DictReader.
        import csv as _csv
        rows_m = []
        with open(args.multicp) as f:
            for r in _csv.DictReader(f):
                rows_m.append(r)
        etas = [float(x) for x in args.multicp_etas.split(",")]
        multi_cp_plot(rows_m, f"{OUTPUT_DIR}/multicp_results.png", etas)
    else:
        print(f"Multi-CP CSV not found: {args.multicp}")


if __name__ == "__main__":
    main()
