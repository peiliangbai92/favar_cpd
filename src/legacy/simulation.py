"""
simulation.py

Main Monte Carlo driver.

Iterates: Case × (N, T) × ε × method × reps, recording (eta_hat - eta)
for each. Writes results to outputs/simulation_results.csv.

Run:
    .venv/bin/python src/simulation.py --reps 200

For quick smoke test:
    .venv/bin/python src/simulation.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from dataclasses import dataclass

import numpy as np

from dgp import make_dgp, sample_data
from methods import METHODS, estimate_cp


OUTPUT_DIR = "outputs"


@dataclass
class Config:
    dgps: tuple[str, ...]
    N_grid: tuple[int, ...]
    T_grid: tuple[int, ...]
    eps_grid: tuple[float, ...]
    reps: int
    r: int = 3
    K: int = 1
    eta: float = 0.4
    rho_bar: float = 0.85
    Sigma_e_diag: float = 1.0
    trim: float = 0.1
    step: int = 1
    seed: int = 0


def smoke_config() -> Config:
    return Config(
        dgps=("A", "B", "C", "D", "E"),
        N_grid=(30,),
        T_grid=(80,),
        eps_grid=(1.0,),
        reps=10,
    )


def standard_config() -> Config:
    """~25-35 min target on a single core."""
    return Config(
        dgps=("A", "B", "C", "D", "E"),
        N_grid=(50, 100, 200),
        T_grid=(200, 400),
        eps_grid=(0.3, 1.0),
        reps=150,
        step=2,
    )


def vanishing_break_config() -> Config:
    return Config(
        dgps=("D",),
        N_grid=(100,),
        T_grid=(400,),
        eps_grid=(0.05, 0.1, 0.2, 0.5, 1.0),
        reps=300,
    )


def run(cfg: Config, csv_path: str):
    rng = np.random.default_rng(cfg.seed)
    d_z = cfg.r + cfg.K

    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dgp", "N", "T", "eps", "method", "rep",
                    "eta_true", "eta_hat", "abs_err", "elapsed"])

        total_combos = (len(cfg.dgps) * len(cfg.N_grid) * len(cfg.T_grid)
                        * len(cfg.eps_grid) * len(METHODS))
        combo_idx = 0
        t_start = time.time()

        for dgp in cfg.dgps:
            for N in cfg.N_grid:
                for T in cfg.T_grid:
                    for eps in cfg.eps_grid:
                        for method in METHODS:
                            combo_idx += 1
                            t_combo = time.time()
                            errs = []
                            for rep in range(cfg.reps):
                                local_rng = np.random.default_rng(
                                    cfg.seed * 100003 + rep)
                                R1, R2 = make_dgp(dgp, N, cfg.r, cfg.K, eps,
                                                  cfg.rho_bar, local_rng)
                                X = sample_data(R1, R2, T, cfg.eta,
                                                cfg.Sigma_e_diag, local_rng)
                                eta_hat, _, _ = estimate_cp(
                                    X, d_z, method, trim=cfg.trim,
                                    step=cfg.step)
                                err = abs(eta_hat - cfg.eta)
                                errs.append(err)
                                w.writerow([dgp, N, T, eps, method, rep,
                                            cfg.eta, eta_hat, err,
                                            time.time() - t_combo])
                            mean_err = np.mean(errs)
                            elapsed_combo = time.time() - t_combo
                            elapsed_total = time.time() - t_start
                            print(f"[{combo_idx:3d}/{total_combos}] "
                                  f"dgp={dgp} N={N} T={T} eps={eps:.2f} "
                                  f"method={method:5s} "
                                  f"mean|err|={mean_err:.4f} "
                                  f"({elapsed_combo:.1f}s, "
                                  f"total {elapsed_total:.0f}s)")

    print(f"\nDone. Output: {csv_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="Quick smoke test config")
    ap.add_argument("--vanishing", action="store_true",
                    help="Vanishing-break magnitude sweep only")
    ap.add_argument("--reps", type=int, default=None,
                    help="Override the reps setting")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.smoke:
        cfg = smoke_config()
        default_out = f"{OUTPUT_DIR}/sim_smoke.csv"
    elif args.vanishing:
        cfg = vanishing_break_config()
        default_out = f"{OUTPUT_DIR}/sim_vanishing.csv"
    else:
        cfg = standard_config()
        default_out = f"{OUTPUT_DIR}/sim_standard.csv"

    if args.reps is not None:
        cfg.reps = args.reps

    out = args.out or default_out
    run(cfg, out)


if __name__ == "__main__":
    main()
