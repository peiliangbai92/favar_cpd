"""
sweep_w0.py

Sweep the horizon-0 weight w0 across {None, 0, 0.001, 0.01, 0.1, 0.5}
and all 4 break modes, then tabulate the resulting

  - path-length lower bound (c_star, min over reps)
  - straightness ratio (mean over reps)
  - population peak hit rate (fraction within one s-grid step of eta)
  - D(eta) / D(s_hat)  (min over reps)

to see whether a horizon-weighted norm rescues Lemma A.2's
strict-uniqueness for Phi-only breaks while keeping the other modes
healthy.

Run:
    .venv/bin/python src/sweep_w0.py
"""

from __future__ import annotations

import numpy as np

from verify_lemma_a2 import (
    RegimeParams, draw_regime, stationary_cov,
    compute_omega_path, H_norm,
    straightness_ratio, path_length_ratio,
    population_contrast, build_weights,
)


def run_one_config(break_mode: str, w0: float | None,
                   reps: int = 25, N: int = 100, r: int = 3,
                   K: int = 1, H: int = 6, eta: float = 0.4,
                   seed: int = 0, rho_bar: float = 0.85,
                   n_alpha: int = 21, n_s: int = 41,
                   cp_min: float = 0.1) -> dict:
    rng = np.random.default_rng(seed)
    alpha_grid = np.linspace(0.0, 1.0, n_alpha)
    s_grid = np.linspace(cp_min, 1 - cp_min, n_s)
    weights = build_weights(H, w0) if w0 is not None else None

    straight = []
    path = []
    peak_err = []
    rel_peak = []

    for _ in range(reps):
        R1 = draw_regime(N, r, K, rho_bar, rng)
        R2 = draw_regime(N, r, K, rho_bar, rng)
        if break_mode == "lambda":
            R2 = RegimeParams(Lam=R2.Lam, Phi=R1.Phi, Sigma_v=R1.Sigma_v,
                              Gamma_0=R1.Gamma_0, Gamma_1=R1.Gamma_1)
        elif break_mode == "phi":
            G0 = stationary_cov(R2.Phi, R1.Sigma_v)
            R2 = RegimeParams(Lam=R1.Lam, Phi=R2.Phi, Sigma_v=R1.Sigma_v,
                              Gamma_0=G0, Gamma_1=R2.Phi @ G0)
        elif break_mode == "sigma_v":
            G0 = stationary_cov(R1.Phi, R2.Sigma_v)
            R2 = RegimeParams(Lam=R1.Lam, Phi=R1.Phi, Sigma_v=R2.Sigma_v,
                              Gamma_0=G0, Gamma_1=R1.Phi @ G0)

        Omegas = compute_omega_path(R1, R2, alpha_grid, H)
        if H_norm(Omegas[-1] - Omegas[0], weights) < 1e-8:
            continue

        straight.append(straightness_ratio(Omegas, alpha_grid, weights))
        path.append(path_length_ratio(Omegas, alpha_grid, weights))

        D = population_contrast(R1, R2, eta, s_grid, H, weights=weights)
        s_hat = s_grid[int(np.argmax(D))]
        peak_err.append(abs(s_hat - eta))
        eta_idx = int(np.argmin(np.abs(s_grid - eta)))
        rel_peak.append(D[eta_idx] / max(D.max(), 1e-12))

    grid_step = s_grid[1] - s_grid[0]
    sv = np.array(straight)
    pr = np.array(path)
    pe = np.array(peak_err)
    rp = np.array(rel_peak)

    return {
        "straight_mean": sv.mean(),
        "c_star_min": pr.min(),
        "peak_hit": (pe <= grid_step + 1e-9).mean(),
        "D_eta_ratio_min": rp.min(),
        "D_eta_ratio_mean": rp.mean(),
    }


def main():
    break_modes = ["all", "lambda", "phi", "sigma_v"]
    w0_values = [None, 0.0, 0.001, 0.01, 0.1, 0.5]

    print(f"{'mode':<10s} {'w0':>8s} {'c*_min':>8s} "
          f"{'straight':>9s} {'peak_hit':>9s} {'D(eta)/D(s_hat) min/mean':>26s}")
    print("-" * 75)

    for mode in break_modes:
        for w0 in w0_values:
            res = run_one_config(mode, w0)
            w0_str = "uniform" if w0 is None else f"{w0:.3f}"
            print(f"{mode:<10s} {w0_str:>8s} {res['c_star_min']:8.3f} "
                  f"{res['straight_mean']:9.2f} {res['peak_hit']:9.2%} "
                  f"{res['D_eta_ratio_min']:>10.3f} / {res['D_eta_ratio_mean']:.3f}")
        print()


if __name__ == "__main__":
    main()
