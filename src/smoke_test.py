"""smoke_test.py

Sanity check the new (Lin–Michailidis + Rohe–Zeng) FAVAR
change-point pipeline. We run a small Monte Carlo on each of the five
Cases (A–E) and verify:

  • Cases A–D (genuine break in (Λ, Γ, A))
      → η̂ ≈ η with high probability
      → ω_T > 0 by construction

  • Case E (signed-permutation null)
      → η̂ should be approximately uniform on the trimmed interval
      → ω_T = 0 by construction
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from dgp import make_dgp, sample_data, omega_gap
from methods import estimate_cp


def run_one_case(case: str, N: int, T: int, r: int, p_X: int, d: int,
                 eta: float, reps: int, seed: int,
                 eps: float = 1.0, factor_df: float = 5.0,
                 methods: tuple = ("qmle",),
                 verbose: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    etas_hat = {m: [] for m in methods}
    omegas = []
    t0 = time.time()
    for rep in range(reps):
        R1, R2 = make_dgp(case, N, r, p_X, d, eps=eps, rng=rng)
        omegas.append(omega_gap(R1, R2))
        Y, X = sample_data(R1, R2, T, eta, factor_df=factor_df, rng=rng)
        for m in methods:
            eta_hat, _, _ = estimate_cp(Y, X, r, d, method=m, trim=0.1, step=2)
            etas_hat[m].append(eta_hat)
    elapsed = time.time() - t0
    summary = {
        "case": case,
        "omega_mean": float(np.mean(omegas)),
        "omega_max": float(np.max(omegas)),
        "reps": reps,
        "elapsed_s": elapsed,
    }
    for m in methods:
        arr = np.array(etas_hat[m])
        abs_err = np.abs(arr - eta)
        hit_rate = float(np.mean(abs_err * T <= 4))
        summary[f"{m}_eta_mean"] = float(np.mean(arr))
        summary[f"{m}_eta_std"] = float(np.std(arr))
        summary[f"{m}_mse_T2"] = float(np.mean((arr - eta) ** 2) * T ** 2)
        summary[f"{m}_hit"] = hit_rate
    if verbose:
        head = f"  Case {case}: ω̄={summary['omega_mean']:.3f}"
        method_strs = [f"{m}: η̄={summary[f'{m}_eta_mean']:.3f} hit={summary[f'{m}_hit']:.2f}"
                       for m in methods]
        print(f"{head}  | " + "  | ".join(method_strs) + f"  [{elapsed:.1f}s]")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=80)
    p.add_argument("--T", type=int, default=200)
    p.add_argument("--r", type=int, default=2)
    p.add_argument("--p_X", type=int, default=1)
    p.add_argument("--d", type=int, default=1)
    p.add_argument("--eta", type=float, default=0.4)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cases", type=str, default="A,B,C,D,E")
    p.add_argument("--methods", type=str, default="qmle",
                   help="comma-separated subset of qmle,lam,var")
    args = p.parse_args()

    methods = tuple(m.strip() for m in args.methods.split(","))
    print(f"Smoke test: N={args.N} T={args.T} r={args.r} p_X={args.p_X} "
          f"d={args.d} η={args.eta} reps={args.reps} methods={methods}")
    for case in args.cases.split(","):
        case = case.strip()
        run_one_case(case, args.N, args.T, args.r, args.p_X, args.d,
                     args.eta, args.reps, args.seed, methods=methods)


if __name__ == "__main__":
    main()
