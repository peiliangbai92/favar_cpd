"""
dgp.py

Data-generating process for FAVAR change-point Monte Carlo.

Generates a synthetic FAVAR sample of length T with a break at
time eta*T. Five scenarios A-E supported (see simulation_design.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.linalg import qr

from verify_lemma_a2 import RegimeParams, draw_regime, stationary_cov


@dataclass
class FAVARSample:
    X: np.ndarray              # (T, N)
    eta_true: float            # true CP fraction
    R1: RegimeParams
    R2: RegimeParams


def _scale_break(R1: RegimeParams, R2_raw: RegimeParams,
                 eps: float) -> RegimeParams:
    """Interpolate R2_raw toward R1 by factor (1 - eps)."""
    Lam = (1 - eps) * R1.Lam + eps * R2_raw.Lam
    Phi = (1 - eps) * R1.Phi + eps * R2_raw.Phi
    Sigma_v = (1 - eps) * R1.Sigma_v + eps * R2_raw.Sigma_v
    G0 = stationary_cov(Phi, Sigma_v)
    return RegimeParams(Lam=Lam, Phi=Phi, Sigma_v=Sigma_v,
                        Gamma_0=G0, Gamma_1=Phi @ G0)


def make_dgp(dgp: str, N: int, r: int, K: int, eps: float,
             rho_bar: float, rng: np.random.Generator
             ) -> tuple[RegimeParams, RegimeParams]:
    """Build (R1, R2) for the requested Case.

    dgp ∈ {"A", "B", "C", "D", "E"}:
      A: Λ-only break
      B: Φ-only break
      C: Σv-only break
      D: joint break (all three differ)
      E: compensating shift (Λ→ΛR, Φ→R⁻¹ΦR, Σv→R⁻¹ΣvR⁻ᵀ; Ω unchanged)
    """
    R1 = draw_regime(N, r, K, rho_bar, rng)
    R2_raw = draw_regime(N, r, K, rho_bar, rng)

    if dgp == "A":  # Λ-only
        R2 = RegimeParams(Lam=R2_raw.Lam, Phi=R1.Phi, Sigma_v=R1.Sigma_v,
                          Gamma_0=R1.Gamma_0, Gamma_1=R1.Gamma_1)
    elif dgp == "B":  # Φ-only
        G0 = stationary_cov(R2_raw.Phi, R1.Sigma_v)
        R2 = RegimeParams(Lam=R1.Lam, Phi=R2_raw.Phi, Sigma_v=R1.Sigma_v,
                          Gamma_0=G0, Gamma_1=R2_raw.Phi @ G0)
    elif dgp == "C":  # Σv-only
        G0 = stationary_cov(R1.Phi, R2_raw.Sigma_v)
        R2 = RegimeParams(Lam=R1.Lam, Phi=R1.Phi, Sigma_v=R2_raw.Sigma_v,
                          Gamma_0=G0, Gamma_1=R1.Phi @ G0)
    elif dgp == "D":  # joint
        R2 = R2_raw
    elif dgp == "E":  # compensating shift — Ω unchanged
        d_z = r + K
        G = rng.standard_normal((d_z, d_z))
        Q, _ = qr(G)
        Lam2 = R1.Lam @ Q
        Phi2 = Q.T @ R1.Phi @ Q
        Sigma_v2 = Q.T @ R1.Sigma_v @ Q
        G0 = stationary_cov(Phi2, Sigma_v2)
        R2 = RegimeParams(Lam=Lam2, Phi=Phi2, Sigma_v=Sigma_v2,
                          Gamma_0=G0, Gamma_1=Phi2 @ G0)
    else:
        raise ValueError(f"Unknown Case: {dgp}")

    if eps < 1.0 and dgp != "E":
        R2 = _scale_break(R1, R2, eps)

    return R1, R2


def draw_multi_regime(N: int, r: int, K: int, n_regimes: int,
                      rho_bar: float,
                      rng: np.random.Generator) -> list[RegimeParams]:
    """Draw n_regimes independent regime triples (Λ, Φ, Σv)."""
    return [draw_regime(N, r, K, rho_bar, rng) for _ in range(n_regimes)]


def sample_multi_cp_data(regimes: list[RegimeParams], T: int,
                         etas: list[float], Sigma_e_diag: float,
                         rng: np.random.Generator) -> np.ndarray:
    """Sample X from a piecewise-FAVAR with breaks at etas[0]·T, …, etas[m-1]·T.

    len(regimes) = m + 1 (one regime per segment).
    """
    m = len(etas)
    assert len(regimes) == m + 1, "need m+1 regimes for m breaks"
    breaks = [int(np.floor(e * T)) for e in etas] + [T]
    N, d_z = regimes[0].Lam.shape
    X = np.empty((T, N))
    Z = np.zeros((T, d_z))
    Z[0] = rng.multivariate_normal(np.zeros(d_z), regimes[0].Gamma_0)
    seg = 0
    for t in range(1, T):
        while t > breaks[seg]:
            seg += 1
        R = regimes[seg]
        v_t = rng.multivariate_normal(np.zeros(d_z), R.Sigma_v)
        Z[t] = R.Phi @ Z[t - 1] + v_t
    seg = 0
    e_std = np.sqrt(Sigma_e_diag)
    for t in range(T):
        while t > breaks[seg]:
            seg += 1
        R = regimes[seg]
        e_t = rng.standard_normal(N) * e_std
        X[t] = R.Lam @ Z[t] + e_t
    return X


def sample_data(R1: RegimeParams, R2: RegimeParams, T: int, eta: float,
                Sigma_e_diag: float, rng: np.random.Generator) -> np.ndarray:
    """Sample X[t] from the FAVAR with break at floor(eta*T).

    Returns X of shape (T, N).
    """
    N, d_z = R1.Lam.shape
    t_break = int(np.floor(eta * T))
    X = np.empty((T, N))

    Z = np.zeros((T, d_z))
    Z[0] = rng.multivariate_normal(np.zeros(d_z), R1.Gamma_0)
    for t in range(1, T):
        if t <= t_break:
            v_t = rng.multivariate_normal(np.zeros(d_z), R1.Sigma_v)
            Z[t] = R1.Phi @ Z[t - 1] + v_t
        else:
            v_t = rng.multivariate_normal(np.zeros(d_z), R2.Sigma_v)
            Z[t] = R2.Phi @ Z[t - 1] + v_t

    e_std = np.sqrt(Sigma_e_diag)
    for t in range(T):
        e_t = rng.standard_normal(N) * e_std
        if t <= t_break:
            X[t] = R1.Lam @ Z[t] + e_t
        else:
            X[t] = R2.Lam @ Z[t] + e_t

    return X
