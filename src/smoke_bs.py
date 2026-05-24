"""smoke_bs.py — binary segmentation smoke test for multi-CP.

Three-regime FAVAR with breaks at eta1 = 0.30 and eta2 = 0.70.
All three regimes drawn independently (joint-break Case D).

Reports per-method:
  • Pr(n_det == 2)
  • Mean | hat eta_j - eta_j | * T  for the best matched pair
  • Match rate (both within 4 obs of truth)
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from dgp import draw_regime, sample_one_regime_W
from methods import binary_segmentation


def _sample_three_regime(N: int, T: int, r: int, p_X: int, d: int,
                          etas: tuple[float, float],
                          factor_df: float,
                          rng: np.random.Generator
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Sample (Y, X) with two breaks (three regimes), Case-D draws."""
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


def _match_pair(detected: list[int], truths: list[int], tol: int = 4
                ) -> tuple[bool, float, float]:
    """Greedy bijection between detected and truth; returns
    (gold_match, dist1*T_units, dist2*T_units) for the two truths."""
    if len(detected) < 2:
        return False, float("nan"), float("nan")
    # Try all pair assignments
    best = None
    from itertools import permutations
    for k1, k2 in permutations(detected, 2):
        d1 = abs(k1 - truths[0])
        d2 = abs(k2 - truths[1])
        score = d1 + d2
        if best is None or score < best[0]:
            best = (score, d1, d2)
    d1 = best[1]
    d2 = best[2]
    return (d1 <= tol and d2 <= tol), float(d1), float(d2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=60)
    p.add_argument("--T", type=int, default=300)
    p.add_argument("--r", type=int, default=2)
    p.add_argument("--p_X", type=int, default=1)
    p.add_argument("--d", type=int, default=1)
    p.add_argument("--eta1", type=float, default=0.30)
    p.add_argument("--eta2", type=float, default=0.70)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--methods", type=str, default="qmle,lam,var")
    p.add_argument("--tau", type=float, default=None,
                   help="BS threshold; if None, set to T*(N/10)")
    args = p.parse_args()

    methods = tuple(m.strip() for m in args.methods.split(","))
    truths = [int(np.floor(args.eta1 * args.T)), int(np.floor(args.eta2 * args.T))]
    if args.tau is None:
        # Heuristic threshold: roughly the scale of the log-likelihood gap.
        # Calibrated to be neither too lax nor too strict for our sample sizes.
        args.tau = args.N * np.log(args.T) * 2.0

    print(f"BS smoke: N={args.N} T={args.T} two breaks at (η1, η2)=({args.eta1}, {args.eta2})")
    print(f"  threshold τ = {args.tau:.1f}, reps={args.reps}\n")

    for method in methods:
        rng = np.random.default_rng(args.seed)
        n_match2 = 0
        n_gold = 0
        sum_d1 = 0.0
        sum_d2 = 0.0
        t0 = time.time()
        for rep in range(args.reps):
            Y, X = _sample_three_regime(args.N, args.T, args.r, args.p_X, args.d,
                                          (args.eta1, args.eta2),
                                          factor_df=5.0, rng=rng)
            ks = binary_segmentation(Y, X, args.r, args.d, tau=args.tau,
                                      method=method, trim=0.1, step=4,
                                      max_depth=4)
            if len(ks) == 2:
                n_match2 += 1
            gold, d1, d2 = _match_pair(ks, truths, tol=4)
            if gold:
                n_gold += 1
            if not (np.isnan(d1) or np.isnan(d2)):
                sum_d1 += d1
                sum_d2 += d2
        elapsed = time.time() - t0
        match_count = max(n_match2, 1)
        print(f"  {method}: n=2 in {n_match2}/{args.reps}, gold {n_gold}/{args.reps}, "
              f"avg |Δ| = ({sum_d1/match_count:.1f}, {sum_d2/match_count:.1f}) obs  [{elapsed:.1f}s]")


if __name__ == "__main__":
    main()
