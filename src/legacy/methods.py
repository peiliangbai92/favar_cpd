"""
methods.py

Three CPD methods that share the same sub-sample plug-in QMLE but
differ in which layer of the log-likelihood is used:

  qmle : log|Sigma_v| + N log sigma_e^2     (full QMLE — our method)
  lam  :                  N log sigma_e^2   (measurement-only, ≈ Bai-Han-Shi)
  var  : log|Sigma_v|                       (transition-only)

All three return a contrast D_T(k) for k in the trimmed range; the
estimator is eta_hat = argmax_k D_T(k) / T.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.linalg import inv, slogdet
from scipy.linalg import eigh as scipy_eigh


METHODS = ("qmle", "lam", "var")


def subsample_qmle(X_sub: np.ndarray, d_z: int) -> dict:
    """Compute (Lam_hat, Phi_hat, Sigma_v_hat, sigma_e_sq_hat) on X_sub.

    X_sub: (T_sub, N) array of observations.
    d_z = r + K, number of latent dimensions for the FAVAR state.
    """
    T_sub, N = X_sub.shape
    # Sample cross-section covariance (N x N)
    Sigma_X = (X_sub.T @ X_sub) / T_sub  # N x N

    # Top-d_z eigenvalues/eigenvectors via partial eigendecomp
    # scipy_eigh with subset_by_index returns ascending eigenvalues.
    lo = N - d_z
    hi = N - 1
    vals_top, vecs_top = scipy_eigh(Sigma_X, subset_by_index=[lo, hi])
    # Reverse to descending
    order = np.argsort(vals_top)[::-1]
    vals_top = vals_top[order]
    vecs_top = vecs_top[:, order]
    Lam_hat = vecs_top * np.sqrt(N)  # N x d_z

    # Sigma_e^2 estimator: trace minus top eigenvalues
    trace_Sigma_X = float(np.trace(Sigma_X))
    sigma_e_sq = (trace_Sigma_X - vals_top.sum()) / N
    sigma_e_sq = max(sigma_e_sq, 1e-10)

    # Factor estimator: F_hat = Lam_hat^T X / N (with Lam_hat'Lam_hat/N = I)
    F_hat = (X_sub @ Lam_hat) / N  # (T_sub, d_z)

    # VAR(1): F_t = Phi F_{t-1} + v_t, fit by OLS
    if T_sub >= 2:
        F_lag = F_hat[:-1]                     # (T_sub - 1, d_z)
        F_cur = F_hat[1:]                       # (T_sub - 1, d_z)
        F_lag_TF = F_lag.T @ F_lag              # (d_z, d_z)
        Phi_hat = (F_cur.T @ F_lag) @ inv(F_lag_TF + 1e-10 * np.eye(d_z))
        resid = F_cur - F_lag @ Phi_hat.T
        Sigma_v_hat = (resid.T @ resid) / (T_sub - 1)
        Sigma_v_hat = 0.5 * (Sigma_v_hat + Sigma_v_hat.T) \
                      + 1e-10 * np.eye(d_z)
    else:
        Phi_hat = np.zeros((d_z, d_z))
        Sigma_v_hat = np.eye(d_z)

    return {
        "Lam": Lam_hat, "Phi": Phi_hat,
        "Sigma_v": Sigma_v_hat,
        "sigma_e_sq": sigma_e_sq,
        "T_sub": T_sub, "N": N,
    }


def loglik_term(params: dict, method: Literal["qmle", "lam", "var"]) -> float:
    """Per-sub-sample log-likelihood (up to additive const)."""
    T_sub = params["T_sub"]
    N = params["N"]
    _, logdet_Sv = slogdet(params["Sigma_v"])
    log_sig_e = np.log(params["sigma_e_sq"])
    if method == "qmle":
        return -0.5 * T_sub * (logdet_Sv + N * log_sig_e)
    if method == "lam":
        return -0.5 * T_sub * (N * log_sig_e)
    if method == "var":
        return -0.5 * T_sub * (logdet_Sv)
    raise ValueError(f"Unknown method {method}")


def contrast_curve(X: np.ndarray, d_z: int,
                   method: Literal["qmle", "lam", "var"],
                   trim: float = 0.1, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Compute D_T(k) over candidate k in the trimmed range.

    Returns (k_grid, D_values).
    """
    T = X.shape[0]
    lo = max(int(np.ceil(trim * T)), d_z + 2)
    hi = min(T - lo, T - d_z - 2)

    full = subsample_qmle(X, d_z)
    ell_full = loglik_term(full, method)

    k_grid = np.arange(lo, hi, step)
    D = np.empty(len(k_grid), dtype=float)
    for i, k in enumerate(k_grid):
        p1 = subsample_qmle(X[:k], d_z)
        p2 = subsample_qmle(X[k:], d_z)
        D[i] = loglik_term(p1, method) + loglik_term(p2, method) - ell_full

    return k_grid, D


def estimate_cp(X: np.ndarray, d_z: int,
                method: Literal["qmle", "lam", "var"],
                trim: float = 0.1, step: int = 1) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (eta_hat, k_grid, D_curve)."""
    k_grid, D = contrast_curve(X, d_z, method, trim=trim, step=step)
    k_hat = k_grid[int(np.argmax(D))]
    eta_hat = k_hat / X.shape[0]
    return eta_hat, k_grid, D
