"""
analyze_distribution.py

For each (Case, method, N, T, ε) cell, report the empirical
distribution of η̂ across replications:

  - n_reps
  - mean(η̂_T)  (in observation units, i.e., η̂·T)
  - std(η̂_T)
  - median(η̂_T)
  - bias η̂_T − η_T
  - detection rates at tolerances τ ∈ {1, 5, 10} observations
    (i.e., |η̂ − η|·T ≤ τ)

Also produce histogram plots of η̂·T for selected cells.

Run:
    .venv/bin/python src/analyze_distribution.py
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_csv(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("N", "T", "rep"):
                r[k] = int(r[k])
            for k in ("eps", "eta_true", "eta_hat", "abs_err"):
                r[k] = float(r[k])
            rows.append(r)
    return rows


def cells(rows: list[dict]):
    """Group rows by (dgp, method, N, T, eps)."""
    g = defaultdict(list)
    for r in rows:
        key = (r["dgp"], r["method"], r["N"], r["T"], r["eps"])
        g[key].append(r)
    return g


def detection_rate(rows, tol_obs: float) -> float:
    """Fraction of reps with |η̂ − η|·T ≤ tol_obs."""
    hits = sum(1 for r in rows if r["abs_err"] * r["T"] <= tol_obs + 1e-9)
    return hits / len(rows)


def summarize_cell(rows: list[dict]) -> dict:
    eta_hat_T = np.array([r["eta_hat"] * r["T"] for r in rows])
    eta_true_T = rows[0]["eta_true"] * rows[0]["T"]
    n = len(rows)
    return {
        "n_reps": n,
        "eta_true_T": eta_true_T,
        "mean": float(np.mean(eta_hat_T)),
        "std": float(np.std(eta_hat_T, ddof=1)),
        "median": float(np.median(eta_hat_T)),
        "bias": float(np.mean(eta_hat_T) - eta_true_T),
        "detect_1": detection_rate(rows, 1),
        "detect_5": detection_rate(rows, 5),
        "detect_10": detection_rate(rows, 10),
    }


def print_table(rows: list[dict], header: str):
    print(f"\n=== {header} ===")
    print(f"{'Case':>4} {'method':>6} {'N':>4} {'T':>5} {'eps':>5} "
          f"{'n':>4} {'η_T':>6} {'mean(η̂_T)':>11} {'std':>7} "
          f"{'bias':>7} {'det≤1':>6} {'det≤5':>6} {'det≤10':>7}")
    print("-" * 90)
    grouped = cells(rows)
    for key in sorted(grouped):
        dgp, method, N, T, eps = key
        s = summarize_cell(grouped[key])
        print(f"{dgp:>4} {method:>6} {N:>4} {T:>5} {eps:>5.2f} "
              f"{s['n_reps']:>4} {s['eta_true_T']:>6.0f} "
              f"{s['mean']:>11.2f} {s['std']:>7.2f} "
              f"{s['bias']:>+7.2f} {s['detect_1']:>6.2%} "
              f"{s['detect_5']:>6.2%} {s['detect_10']:>7.2%}")


def plot_hist_for_cells(rows: list[dict],
                        targets: list[tuple],
                        out_path: str):
    """Plot histograms of η̂·T for the requested cells.

    targets: list of (dgp, method, N, T, eps) tuples to plot, side-by-side.
    """
    grouped = cells(rows)
    n_plots = len(targets)
    ncols = min(n_plots, 3)
    nrows = (n_plots + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3 * nrows),
                              squeeze=False)
    for i, key in enumerate(targets):
        ax = axes[i // ncols, i % ncols]
        if key not in grouped:
            ax.set_title(f"{key}: NO DATA")
            continue
        rs = grouped[key]
        eta_hat_T = np.array([r["eta_hat"] * r["T"] for r in rs])
        eta_true_T = rs[0]["eta_true"] * rs[0]["T"]
        T = rs[0]["T"]
        ax.hist(eta_hat_T, bins=30,
                range=(0, T),
                color="steelblue", edgecolor="black", alpha=0.8)
        ax.axvline(eta_true_T, color="red", linestyle="--", lw=2,
                   label=f"η_T={eta_true_T:.0f}")
        m, s = eta_hat_T.mean(), eta_hat_T.std(ddof=1)
        ax.axvline(m, color="orange", linestyle="-", lw=1.5,
                   label=f"mean={m:.1f}, std={s:.1f}")
        dgp, method, N, T_, eps = key
        ax.set_title(f"Case {dgp}, {method}, N={N}, T={T_}, ε={eps}",
                     fontsize=9)
        ax.set_xlabel("η̂ · T (observation index)")
        ax.set_ylabel("count")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    # Hide unused axes
    for j in range(n_plots, nrows * ncols):
        axes[j // ncols, j % ncols].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standard", default="outputs/sim_standard.csv")
    ap.add_argument("--vanishing", default="outputs/sim_vanishing.csv")
    args = ap.parse_args()

    if os.path.exists(args.standard):
        rows = load_csv(args.standard)
        # Filter to N=100, T=400 for compactness in headline table.
        sub = [r for r in rows if r["N"] == 100 and r["T"] == 400]
        print_table(sub, f"Standard config — N=100, T=400 "
                          f"(η_true={sub[0]['eta_true']:.2f})")
        # Full table for the appendix/supplement
        print_table(rows, "Standard config — all (N, T, ε) combinations")

        # Histograms of η̂_T for representative cells
        targets = [
            ("A", "qmle", 100, 400, 1.0),
            ("B", "qmle", 100, 400, 1.0),
            ("C", "qmle", 100, 400, 1.0),
            ("D", "qmle", 100, 400, 1.0),
            ("E", "qmle", 100, 400, 1.0),
            ("D", "lam",  100, 400, 1.0),
        ]
        plot_hist_for_cells(rows, targets,
                            "outputs/eta_hat_distributions.png")
    else:
        print(f"Standard CSV not found: {args.standard}")

    if os.path.exists(args.vanishing):
        rows_v = load_csv(args.vanishing)
        print_table(rows_v, "Vanishing-break sweep (Case D, N=100, T=400)")


if __name__ == "__main__":
    main()
