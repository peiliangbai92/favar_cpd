"""simulation.py — Monte Carlo driver for the new (Varimax + LASSO)
FAVAR change-point pipeline.

Three modes, selected by --mode:

    standard   : single-CP grid over (Case, N, T, eps, rep)
    vanishing  : Case-D sweep over epsilon
    bs         : multi-CP via binary segmentation (two true breaks)

Each row of the output CSV is one (rep, method) outcome.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from itertools import product

import numpy as np

from dgp import make_dgp, sample_data, draw_regime, sample_one_regime_W, omega_gap
from methods import (METHODS, all_contrasts_curve, binary_segmentation,
                     estimate_cp_all_methods)


# ----------------------------------------------------------------------------
# Standard grid: single CP, 5 Cases
# ----------------------------------------------------------------------------


def run_standard(out_path: str, grid: list[dict], reps: int, seed: int,
                 cases: tuple = ("A", "B", "C", "D", "E"),
                 eta: float = 0.4,
                 r: int = 2, p_X: int = 1, d: int = 1,
                 step: int = 4,
                 progress: bool = True) -> None:
    fields = ["case", "N", "T", "eps", "rep", "method", "eta_hat",
              "abs_err_obs", "omega", "elapsed_s"]
    n_cells = len(grid) * len(cases) * reps
    print(f"[standard] {n_cells} reps × 3 methods, writing {out_path}")

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        rng = np.random.default_rng(seed)
        n_done = 0
        t_start = time.time()
        for cfg in grid:
            N, T, eps = cfg["N"], cfg["T"], cfg["eps"]
            for case in cases:
                for rep in range(reps):
                    R1, R2 = make_dgp(case, N, r, p_X, d, eps=eps, rng=rng)
                    om = omega_gap(R1, R2)
                    Y, X = sample_data(R1, R2, T, eta, factor_df=5.0, rng=rng)
                    t0 = time.time()
                    eta_hats = estimate_cp_all_methods(
                        Y, X, r, d, trim=0.1, step=step)
                    dt = time.time() - t0
                    for m in METHODS:
                        eh = eta_hats[m]
                        w.writerow({
                            "case": case, "N": N, "T": T, "eps": eps,
                            "rep": rep, "method": m, "eta_hat": eh,
                            "abs_err_obs": abs(eh - eta) * T if eh == eh else float("nan"),
                            "omega": om, "elapsed_s": dt,
                        })
                    n_done += 1
                    if progress and n_done % 5 == 0:
                        el = time.time() - t_start
                        eta_est = el * (n_cells - n_done) / max(n_done, 1)
                        sys.stdout.write(
                            f"\r  [{n_done}/{n_cells}] case={case} N={N} T={T} "
                            f"eps={eps} elapsed={el:.0f}s ETA={eta_est:.0f}s   ")
                        sys.stdout.flush()
        if progress:
            print()


# ----------------------------------------------------------------------------
# Vanishing-break sweep on Case D
# ----------------------------------------------------------------------------


def run_vanishing(out_path: str, eps_list: list[float], reps: int,
                  seed: int, N: int, T: int,
                  eta: float = 0.4,
                  r: int = 2, p_X: int = 1, d: int = 1,
                  step: int = 4) -> None:
    fields = ["case", "N", "T", "eps", "rep", "method", "eta_hat",
              "abs_err_obs", "omega", "elapsed_s"]
    n_cells = len(eps_list) * reps
    print(f"[vanishing] Case D, N={N}, T={T}, {n_cells} reps × 3 methods → {out_path}")

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        rng = np.random.default_rng(seed)
        n_done = 0
        t_start = time.time()
        for eps in eps_list:
            for rep in range(reps):
                R1, R2 = make_dgp("D", N, r, p_X, d, eps=eps, rng=rng)
                om = omega_gap(R1, R2)
                Y, X = sample_data(R1, R2, T, eta, factor_df=5.0, rng=rng)
                t0 = time.time()
                eta_hats = estimate_cp_all_methods(Y, X, r, d,
                                                    trim=0.1, step=step)
                dt = time.time() - t0
                for m in METHODS:
                    eh = eta_hats[m]
                    w.writerow({
                        "case": "D", "N": N, "T": T, "eps": eps,
                        "rep": rep, "method": m, "eta_hat": eh,
                        "abs_err_obs": abs(eh - eta) * T,
                        "omega": om, "elapsed_s": dt,
                    })
                n_done += 1
                el = time.time() - t_start
                eta_est = el * (n_cells - n_done) / max(n_done, 1)
                sys.stdout.write(
                    f"\r  [{n_done}/{n_cells}] eps={eps:.2f} "
                    f"elapsed={el:.0f}s ETA={eta_est:.0f}s    ")
                sys.stdout.flush()
        print()


# ----------------------------------------------------------------------------
# Binary segmentation, two true breaks
# ----------------------------------------------------------------------------


def _sample_three_regime(N, T, r, p_X, d, etas, factor_df, rng):
    R = [draw_regime(N, r, p_X, d, rng=rng) for _ in range(3)]
    breaks = [int(np.floor(e * T)) for e in etas] + [T]
    d_W = R[0].d_W
    W_all = np.empty((T, d_W))
    hist = None
    start = 0
    for seg, end in enumerate(breaks):
        T_seg = end - start
        if T_seg <= 0:
            continue
        W_seg = sample_one_regime_W(T_seg, R[seg], hist, factor_df, rng)
        W_all[start:end] = W_seg
        hist = W_all[max(0, end - d):end]
        start = end
    F = W_all[:, :r]
    X = W_all[:, r:]
    Y = np.empty((T, N))
    start = 0
    for seg, end in enumerate(breaks):
        e_std = np.sqrt(R[seg].sigma_e_sq)
        e = rng.standard_normal((end - start, N)) * e_std
        Y[start:end] = (F[start:end] @ R[seg].Lam.T
                        + X[start:end] @ R[seg].Gam.T + e)
        start = end
    return Y, X


def _match_pair(detected, truths, tol):
    if len(detected) < 2:
        return False, float("nan"), float("nan"), len(detected)
    from itertools import permutations
    best = None
    for k1, k2 in permutations(detected, 2):
        d1, d2 = abs(k1 - truths[0]), abs(k2 - truths[1])
        if best is None or d1 + d2 < best[0]:
            best = (d1 + d2, d1, d2)
    return (best[1] <= tol and best[2] <= tol), float(best[1]), float(best[2]), len(detected)


def run_bs(out_path: str, reps: int, seed: int, N: int, T: int,
           eta1: float = 0.30, eta2: float = 0.70,
           r: int = 2, p_X: int = 1, d: int = 1,
           step: int = 4) -> None:
    fields = ["rep", "method", "n_det", "d1_obs", "d2_obs",
              "gold_match", "elapsed_s"]
    tau_by_method = {"qmle": 2.0 * N * np.log(T),
                     "lam":  2.0 * N * np.log(T),
                     "var":  20.0}
    truths = [int(np.floor(eta1 * T)), int(np.floor(eta2 * T))]
    print(f"[bs] N={N}, T={T}, (η1,η2)=({eta1},{eta2}), {reps} reps, τ={tau_by_method}")

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        rng = np.random.default_rng(seed)
        t_start = time.time()
        for rep in range(reps):
            Y, X = _sample_three_regime(N, T, r, p_X, d,
                                          (eta1, eta2), 5.0, rng)
            for m in METHODS:
                t0 = time.time()
                ks = binary_segmentation(Y, X, r, d, tau=tau_by_method[m],
                                          method=m, trim=0.1, step=step,
                                          max_depth=4)
                dt = time.time() - t0
                gold, d1, d2, n_det = _match_pair(ks, truths, tol=4)
                w.writerow({"rep": rep, "method": m, "n_det": n_det,
                            "d1_obs": d1, "d2_obs": d2,
                            "gold_match": int(gold), "elapsed_s": dt})
            el = time.time() - t_start
            eta_est = el * (reps - rep - 1) / max(rep + 1, 1)
            sys.stdout.write(f"\r  [{rep+1}/{reps}] el={el:.0f}s ETA={eta_est:.0f}s ")
            sys.stdout.flush()
        print()


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def parse_grid(s: str) -> list[dict]:
    """Parse a grid string like 'N=60,T=200,eps=1.0;N=100,T=300,eps=1.0'."""
    cells = []
    for piece in s.split(";"):
        piece = piece.strip()
        if not piece:
            continue
        kv = dict(item.split("=") for item in piece.split(","))
        cells.append({"N": int(kv["N"]), "T": int(kv["T"]),
                      "eps": float(kv["eps"])})
    return cells


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("standard", "vanishing", "bs"),
                   required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--step", type=int, default=4)
    p.add_argument("--r", type=int, default=2)
    p.add_argument("--p_X", type=int, default=1)
    p.add_argument("--d", type=int, default=1)
    # standard mode
    p.add_argument("--grid", type=str,
                   default="N=60,T=200,eps=1.0;N=100,T=300,eps=1.0;N=150,T=400,eps=1.0")
    p.add_argument("--cases", type=str, default="A,B,C,D,E")
    p.add_argument("--eta", type=float, default=0.4)
    # vanishing
    p.add_argument("--eps_list", type=str, default="0.05,0.10,0.20,0.50,1.00")
    p.add_argument("--N", type=int, default=100)
    p.add_argument("--T", type=int, default=400)
    # bs
    p.add_argument("--eta1", type=float, default=0.30)
    p.add_argument("--eta2", type=float, default=0.70)
    args = p.parse_args()

    if args.mode == "standard":
        run_standard(args.out, parse_grid(args.grid), args.reps, args.seed,
                     cases=tuple(c.strip() for c in args.cases.split(",")),
                     eta=args.eta, r=args.r, p_X=args.p_X, d=args.d,
                     step=args.step)
    elif args.mode == "vanishing":
        eps_list = [float(x) for x in args.eps_list.split(",")]
        run_vanishing(args.out, eps_list, args.reps, args.seed,
                      N=args.N, T=args.T, eta=args.eta,
                      r=args.r, p_X=args.p_X, d=args.d, step=args.step)
    elif args.mode == "bs":
        run_bs(args.out, args.reps, args.seed, args.N, args.T,
               eta1=args.eta1, eta2=args.eta2,
               r=args.r, p_X=args.p_X, d=args.d, step=args.step)


if __name__ == "__main__":
    main()
