"""
binary_segmentation.py

Apply binary segmentation to recover multiple change points using
the single-CP QMLE contrast from methods.py.

The threshold is calibrated empirically from the null distribution
of max_k D_T(k) under Case E (compensating shift, no detectable
break) — see calibrate_threshold().

Run as a script for a multi-CP simulation:
    .venv/bin/python src/binary_segmentation.py
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

from dgp import draw_multi_regime, sample_multi_cp_data, make_dgp, sample_data
from methods import contrast_curve, METHODS


MIN_SEG = 60      # minimum sub-segment length to apply single-CP
MIN_TRIM = 0.15   # within-segment trim


@dataclass
class BSResult:
    cps: list[int]       # detected change-points (absolute indices into [0, T-1])
    scores: list[float]  # max contrast at each detected CP


def _single_cp_in_segment(X_seg: np.ndarray, d_z: int,
                          method: Literal["qmle", "lam", "var"],
                          trim: float, step: int) -> tuple[int, float]:
    """Returns (k_hat_local, max_D) for a sub-segment.

    k_hat_local is in [0, len(X_seg)), the candidate CP within the segment.
    """
    k_grid, D = contrast_curve(X_seg, d_z, method, trim=trim, step=step)
    idx = int(np.argmax(D))
    return int(k_grid[idx]), float(D[idx])


def binary_segmentation(X: np.ndarray, d_z: int, threshold: float,
                        method: Literal["qmle", "lam", "var"] = "qmle",
                        trim: float = MIN_TRIM,
                        step: int = 1,
                        min_seg: int = MIN_SEG) -> BSResult:
    """Recursively split [0, T) by single-CP estimator until the
    max contrast falls below `threshold` or sub-segments are too small.

    Returns absolute change-point indices in increasing order.
    """
    T = X.shape[0]
    cps: list[int] = []
    scores: list[float] = []

    # Stack of (start, end) segments to process (end exclusive)
    stack = [(0, T)]
    while stack:
        a, b = stack.pop()
        if b - a < 2 * min_seg:
            continue
        try:
            k_local, score = _single_cp_in_segment(
                X[a:b], d_z, method, trim, step)
        except Exception:
            continue
        if score < threshold:
            continue
        k_abs = a + k_local
        cps.append(k_abs)
        scores.append(score)
        stack.append((a, k_abs))
        stack.append((k_abs, b))

    order = np.argsort(cps)
    return BSResult(cps=[cps[i] for i in order],
                    scores=[scores[i] for i in order])


def calibrate_threshold(N: int, r: int, K: int, T: int,
                        method: Literal["qmle", "lam", "var"],
                        n_calib: int = 100, q: float = 0.95,
                        rho_bar: float = 0.85,
                        Sigma_e_diag: float = 1.0,
                        trim: float = MIN_TRIM, step: int = 1,
                        seed: int = 1234) -> float:
    """Empirical q-quantile of max_k D_T(k) under Case E (null).

    Returns the threshold that controls type-I error per round
    at level (1 - q).
    """
    rng = np.random.default_rng(seed)
    d_z = r + K
    maxes = []
    for _ in range(n_calib):
        R1, R2 = make_dgp("E", N, r, K, 1.0, rho_bar, rng)
        X = sample_data(R1, R2, T, 0.5, Sigma_e_diag, rng)
        _, D = contrast_curve(X, d_z, method, trim=trim, step=step)
        maxes.append(float(D.max()))
    return float(np.quantile(maxes, q))


# ----------------------------------------------------------
# Multi-CP simulation
# ----------------------------------------------------------


def matched_distances(detected: list[int], truth: list[int]) -> list[int]:
    """For each true CP, return the distance to the nearest detected CP
    (or len(detected) marker if no detections)."""
    if not detected:
        return [-1] * len(truth)
    return [min(abs(d - t) for d in detected) for t in truth]


def run_multi_cp_sim(N: int = 100, T: int = 600,
                     etas: tuple[float, ...] = (0.3, 0.7),
                     reps: int = 100, r: int = 3, K: int = 1,
                     rho_bar: float = 0.85, Sigma_e_diag: float = 1.0,
                     trim: float = MIN_TRIM, step: int = 1,
                     methods: tuple[str, ...] = ("qmle", "lam", "var"),
                     n_calib: int = 100, q: float = 0.95,
                     seed: int = 0,
                     out_path: str = "outputs/sim_multicp.csv"):
    """Run binary segmentation on a multi-CP Case and record metrics."""
    rng = np.random.default_rng(seed)
    d_z = r + K
    m = len(etas)
    truth_idx = [int(np.floor(e * T)) for e in etas]

    print(f"=== Multi-CP simulation ===")
    print(f"N={N}, T={T}, true CPs at {truth_idx} (etas={etas}), m={m}")
    print(f"reps={reps}, methods={methods}")

    # Calibrate thresholds for each method
    thresholds = {}
    for method in methods:
        t0 = time.time()
        tau = calibrate_threshold(N, r, K, T, method,
                                  n_calib=n_calib, q=q,
                                  rho_bar=rho_bar,
                                  Sigma_e_diag=Sigma_e_diag,
                                  trim=trim, step=step, seed=seed + 9999)
        thresholds[method] = tau
        print(f"  threshold[{method}] = {tau:.3f} "
              f"(95% quantile of max D under Case E, "
              f"{n_calib} calib reps, {time.time()-t0:.1f}s)")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        header = (["method", "rep", "n_detected"]
                  + [f"dist_cp{j+1}" for j in range(m)]
                  + [f"detected_eta{j+1}" for j in range(m)])
        w.writerow(header)

        for method in methods:
            t0 = time.time()
            n_match_correct = 0     # detected exactly m CPs with all matched
            sum_dists = [0] * m
            for rep in range(reps):
                local = np.random.default_rng(seed * 100003 + rep)
                regimes = draw_multi_regime(N, r, K, m + 1, rho_bar, local)
                X = sample_multi_cp_data(regimes, T, list(etas),
                                         Sigma_e_diag, local)
                res = binary_segmentation(
                    X, d_z, thresholds[method], method=method,
                    trim=trim, step=step)
                dists = matched_distances(res.cps, truth_idx)
                row = ([method, rep, len(res.cps)]
                       + dists
                       + ([res.cps[j] / T if j < len(res.cps) else -1.0
                           for j in range(m)]))
                w.writerow(row)
                if len(res.cps) == m and all(d >= 0 and d <= 4 for d in dists):
                    n_match_correct += 1
                for j, d in enumerate(dists):
                    if d >= 0:
                        sum_dists[j] += d
            mean_dists = [s / reps for s in sum_dists]
            print(f"  [{method:5s}] match_correct={n_match_correct}/{reps}, "
                  f"mean dist by CP = {mean_dists}, "
                  f"({time.time()-t0:.1f}s)")

    print(f"\nDone. Output: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=100)
    ap.add_argument("--T", type=int, default=600)
    ap.add_argument("--etas", type=str, default="0.3,0.7",
                    help="comma-separated list, e.g. 0.3,0.7")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--n-calib", type=int, default=80)
    ap.add_argument("--out", type=str, default="outputs/sim_multicp.csv")
    args = ap.parse_args()
    etas = tuple(float(x) for x in args.etas.split(","))
    run_multi_cp_sim(N=args.N, T=args.T, etas=etas, reps=args.reps,
                     n_calib=args.n_calib, out_path=args.out)


if __name__ == "__main__":
    main()
