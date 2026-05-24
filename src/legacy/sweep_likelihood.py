"""
sweep_likelihood.py

Stress-test the likelihood-based contrast against:
  - various N
  - various break magnitudes (vanishing-break regime)
  - various eta values

We compare it head-to-head against the L2 contrast on the φ-only
break mode (the hardest case for L2).
"""

from __future__ import annotations

import numpy as np

from verify_lemma_a2 import (
    RegimeParams, draw_regime, stationary_cov,
    population_contrast, likelihood_contrast,
)


def shrink_break(R1, R2, eps):
    """Linearly interpolate R2 toward R1 by factor (1 - eps): the
    smaller eps, the closer R2 is to R1 and the smaller the break."""
    return RegimeParams(
        Lam=(1 - eps) * R1.Lam + eps * R2.Lam,
        Phi=(1 - eps) * R1.Phi + eps * R2.Phi,
        Sigma_v=(1 - eps) * R1.Sigma_v + eps * R2.Sigma_v,
        Gamma_0=stationary_cov((1 - eps) * R1.Phi + eps * R2.Phi,
                               (1 - eps) * R1.Sigma_v + eps * R2.Sigma_v),
        Gamma_1=((1 - eps) * R1.Phi + eps * R2.Phi) @
                 stationary_cov((1 - eps) * R1.Phi + eps * R2.Phi,
                                (1 - eps) * R1.Sigma_v + eps * R2.Sigma_v),
    )


def run_one(R1, R2, eta, s_grid, N, H):
    D_l2 = population_contrast(R1, R2, eta, s_grid, H)
    D_lik = likelihood_contrast(R1, R2, eta, s_grid, N)
    eta_idx = int(np.argmin(np.abs(s_grid - eta)))
    return {
        "l2_err": abs(s_grid[int(np.argmax(D_l2))] - eta),
        "l2_ratio": D_l2[eta_idx] / max(D_l2.max(), 1e-12),
        "lik_err": abs(s_grid[int(np.argmax(D_lik))] - eta),
        "lik_ratio": D_lik[eta_idx] / max(D_lik.max(), 1e-12),
    }


def sweep_table(rows, reps=20, r=3, K=1, H=6, eta=0.4, seed=42,
                rho_bar=0.85, n_s=41, cp_min=0.1):
    s_grid = np.linspace(cp_min, 1 - cp_min, n_s)
    print(f"{'desc':<25s} {'L2 hit':>8s} {'L2 ratio min':>14s} "
          f"{'Lik hit':>9s} {'Lik ratio min':>15s}")
    print("-" * 75)
    for desc, params in rows:
        N = params.get("N", 100)
        eps = params.get("eps", 1.0)
        mode = params.get("mode", "all")
        rng = np.random.default_rng(seed)

        l2_errs, l2_ratios, lik_errs, lik_ratios = [], [], [], []
        for _ in range(reps):
            R1 = draw_regime(N, r, K, rho_bar, rng)
            R2 = draw_regime(N, r, K, rho_bar, rng)
            if mode == "phi":
                G0 = stationary_cov(R2.Phi, R1.Sigma_v)
                R2 = RegimeParams(Lam=R1.Lam, Phi=R2.Phi, Sigma_v=R1.Sigma_v,
                                  Gamma_0=G0, Gamma_1=R2.Phi @ G0)
            elif mode == "lambda":
                R2 = RegimeParams(Lam=R2.Lam, Phi=R1.Phi, Sigma_v=R1.Sigma_v,
                                  Gamma_0=R1.Gamma_0, Gamma_1=R1.Gamma_1)
            elif mode == "sigma_v":
                G0 = stationary_cov(R1.Phi, R2.Sigma_v)
                R2 = RegimeParams(Lam=R1.Lam, Phi=R1.Phi, Sigma_v=R2.Sigma_v,
                                  Gamma_0=G0, Gamma_1=R1.Phi @ G0)
            if eps < 1.0:
                R2 = shrink_break(R1, R2, eps)

            res = run_one(R1, R2, eta, s_grid, N, H)
            l2_errs.append(res["l2_err"])
            l2_ratios.append(res["l2_ratio"])
            lik_errs.append(res["lik_err"])
            lik_ratios.append(res["lik_ratio"])

        gs = s_grid[1] - s_grid[0]
        l2_hit = float(np.mean(np.array(l2_errs) <= gs + 1e-9))
        lik_hit = float(np.mean(np.array(lik_errs) <= gs + 1e-9))
        print(f"{desc:<25s} {l2_hit:8.1%} {min(l2_ratios):>14.3f} "
              f"{lik_hit:9.1%} {min(lik_ratios):>15.3f}")


def main():
    print("\n=== N scaling (mode=all, full break) ===")
    sweep_table([
        ("N=50",  {"N": 50, "mode": "all"}),
        ("N=100", {"N": 100, "mode": "all"}),
        ("N=200", {"N": 200, "mode": "all"}),
        ("N=400", {"N": 400, "mode": "all"}),
    ])

    print("\n=== Vanishing-break magnitude (mode=all, N=100) ===")
    sweep_table([
        ("eps=1.0 (full break)",  {"N": 100, "eps": 1.0}),
        ("eps=0.5",               {"N": 100, "eps": 0.5}),
        ("eps=0.2",               {"N": 100, "eps": 0.2}),
        ("eps=0.05",              {"N": 100, "eps": 0.05}),
    ])

    print("\n=== Hardest mode φ-only at varying N ===")
    sweep_table([
        ("phi-only N=50",  {"N": 50, "mode": "phi"}),
        ("phi-only N=100", {"N": 100, "mode": "phi"}),
        ("phi-only N=200", {"N": 200, "mode": "phi"}),
        ("phi-only N=400", {"N": 400, "mode": "phi"}),
    ])

    print("\n=== Different eta locations (mode=all, N=100) ===")
    for e in [0.2, 0.3, 0.5, 0.7, 0.8]:
        sweep_table([(f"eta={e}", {"N": 100, "mode": "all"})], eta=e)


if __name__ == "__main__":
    main()
