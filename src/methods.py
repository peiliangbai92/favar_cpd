"""methods.py

Sub-sample estimator and change-point contrast for the
Lin–Michailidis + Rohe–Zeng FAVAR (post-rewrite framework).

Pipeline on a sub-sample [a:b]:
    S1.  Varimax-rotated PCA on the panel Y -> (Lam_hat, F_hat)
    S2a. LASSO of (Y - Lam_hat F_hat) on X  -> Gam_hat
    S2b. LASSO VAR on W_hat = (F_hat, X)    -> {A_ell_hat}
    S3.  Profile log-likelihood ell_hat[a:b]
            = -(T_ab/2) [log|Sigma_w_hat| + N log sigma_e_hat^2]

Three contrasts share the same plug-in objects but use different
slices of the log-likelihood:
    qmle : full   (the paper's method)
    lam  : N log sigma_e^2  only            (calibration channel only)
    var  : log|Sigma_w|     only            (VAR channel only)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.linalg import inv, slogdet
from scipy.linalg import eigh as scipy_eigh
from sklearn.linear_model import Lasso


METHODS = ("qmle", "lam", "var")
MethodName = Literal["qmle", "lam", "var"]


# ----------------------------------------------------------------------------
# Varimax rotation
# ----------------------------------------------------------------------------


def varimax_rotation(L: np.ndarray, gamma: float = 1.0,
                     n_iter: int = 200, tol: float = 1e-9) -> np.ndarray:
    """Varimax / Kaiser orthogonal rotation of an (N x r) loading matrix.

    Solves: max_R sum_j Var_i ((L R)_{i,j})^2   over R orthogonal.
    Returns the orthogonal rotation R (shape r x r). The rotated loading is L @ R.

    Standard SVD-update algorithm of Kaiser (1958).
    """
    N, r = L.shape
    if r == 1:
        return np.array([[1.0]])
    R = np.eye(r)
    last_d = 0.0
    for _ in range(n_iter):
        LR = L @ R
        # Squared loadings minus their column means
        col_sq = LR ** 2
        if gamma != 0:
            col_means = col_sq.mean(axis=0)
            inner = LR * (col_sq - gamma * col_means)
        else:
            inner = LR * col_sq
        u, s, vt = np.linalg.svd(L.T @ inner, full_matrices=False)
        R = u @ vt
        d = s.sum()
        if abs(d - last_d) < tol:
            break
        last_d = d
    return R


# ----------------------------------------------------------------------------
# Sub-sample estimator
# ----------------------------------------------------------------------------


@dataclass
class SubsampleFit:
    Lam: np.ndarray        # (N, r) Varimax-rotated loadings
    F: np.ndarray          # (T_sub, r) factor scores
    Gam: np.ndarray        # (N, p_X)
    A_list: list           # length d, each (d_W, d_W)
    Sigma_w: np.ndarray    # (d_W, d_W)
    sigma_e_sq: float
    T_sub: int
    N: int

    @property
    def d_W(self) -> int:
        return self.Sigma_w.shape[0]


def _pca_topr(Y_sub: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-r PCA on (T_sub, N) panel. Returns (Lam_pc, F_pc)
    with the normalisation N^{-1} Lam_pc.T @ Lam_pc = I_r.

    F_pc satisfies F_pc = (Y_sub @ Lam_pc) / N.
    """
    T_sub, N = Y_sub.shape
    Sigma_Y = (Y_sub.T @ Y_sub) / T_sub          # (N, N)
    lo = N - r
    hi = N - 1
    vals, vecs = scipy_eigh(Sigma_Y, subset_by_index=[lo, hi])
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    Lam_pc = vecs * np.sqrt(N)
    F_pc = (Y_sub @ Lam_pc) / N
    return Lam_pc, F_pc


def _lasso_multi_response(X_design: np.ndarray, Y_target: np.ndarray,
                          alpha: float) -> np.ndarray:
    """LASSO regression of each column of Y_target on X_design.

    Returns coefficient matrix B of shape (X_design.shape[1], Y_target.shape[1])
    so that Y_target ~= X_design @ B.
    """
    # sklearn's MultiTaskLasso uses group penalty; we want per-response
    # independent l1 penalty, so we run univariate Lasso column-wise.
    p = X_design.shape[1]
    q = Y_target.shape[1]
    B = np.zeros((p, q))
    if alpha <= 0:
        # closed-form OLS for the alpha=0 corner case
        XtX = X_design.T @ X_design
        XtY = X_design.T @ Y_target
        B = np.linalg.solve(XtX + 1e-8 * np.eye(p), XtY)
        return B
    for j in range(q):
        lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=2000)
        lasso.fit(X_design, Y_target[:, j])
        B[:, j] = lasso.coef_
    return B


def subsample_fit(Y: np.ndarray, X: np.ndarray, r: int, d: int,
                  lam_Gam: float | None = None,
                  lam_A: float | None = None) -> SubsampleFit:
    """Fit the FAVAR sub-sample estimator on (Y, X).

    lam_Gam, lam_A: LASSO tuning. If None, default to sqrt(log(N+p_X)/T_sub).
    """
    T_sub, N = Y.shape
    p_X = X.shape[1]
    d_W = r + p_X

    # S1. Varimax-rotated PCA on Y
    Lam_pc, F_pc = _pca_topr(Y, r)
    R = varimax_rotation(Lam_pc, gamma=1.0)
    Lam_hat = Lam_pc @ R                       # (N, r)
    F_hat = F_pc @ R                           # (T_sub, r)

    # S2a. Calibration coefficient Γ:  Y - Λ F = Γ X + e   →   LASSO
    if lam_Gam is None:
        lam_Gam = np.sqrt(np.log(N + p_X) / max(T_sub, 1)) * 0.5
    Y_resid = Y - F_hat @ Lam_hat.T            # (T_sub, N)
    # Regress each Y_resid column on X: Y_resid[:,i] ≈ X @ gamma_i
    # i.e. design = X (T_sub x p_X), target = Y_resid (T_sub x N)
    # Coefficient shape: (p_X, N)  →  Γ = coeffs.T   (N x p_X)
    Gam_coefs = _lasso_multi_response(X, Y_resid, alpha=lam_Gam)
    Gam_hat = Gam_coefs.T                      # (N, p_X)

    # S2b. Sparse VAR on W_hat = (F_hat, X)
    W = np.hstack([F_hat, X])                  # (T_sub, d_W)
    if T_sub <= d:
        A_list = [np.zeros((d_W, d_W)) for _ in range(d)]
        Sigma_w_hat = np.eye(d_W)
    else:
        # Stack lagged regressors: design row at time t is [W_{t-1}; W_{t-2}; ... ; W_{t-d}]
        design = np.hstack([W[d - 1 - ell : T_sub - 1 - ell] for ell in range(d)])
        # rows: t = d, d+1, ..., T_sub - 1  → shape (T_sub - d, d * d_W)
        target = W[d:]                         # (T_sub - d, d_W)
        if lam_A is None:
            lam_A = np.sqrt(np.log(d_W) / max(T_sub - d, 1)) * 0.5
        big_coefs = _lasso_multi_response(design, target, alpha=lam_A)
        # big_coefs: (d * d_W, d_W). Split back into d lag matrices.
        # Coefficient for lag ell: rows ell*d_W : (ell+1)*d_W,  transposed.
        A_list = []
        for ell in range(d):
            block = big_coefs[ell * d_W : (ell + 1) * d_W, :]
            A_list.append(block.T)             # so target ≈ X_lag @ block  →  W_{t-ell-1} → A_ell W_{t-ell-1}^T
        # Residuals + Sigma_w_hat
        W_pred = design @ big_coefs            # (T_sub - d, d_W)
        resid = target - W_pred
        Sigma_w_hat = (resid.T @ resid) / (T_sub - d)
        Sigma_w_hat = 0.5 * (Sigma_w_hat + Sigma_w_hat.T) + 1e-8 * np.eye(d_W)

    # S3 idiosyncratic variance
    # Use the calibration-residual Y - Λ F - Γ X
    e_resid = Y - F_hat @ Lam_hat.T - X @ Gam_hat.T   # (T_sub, N)
    sigma_e_sq = float(np.mean(e_resid ** 2))
    sigma_e_sq = max(sigma_e_sq, 1e-10)

    return SubsampleFit(Lam=Lam_hat, F=F_hat, Gam=Gam_hat, A_list=A_list,
                        Sigma_w=Sigma_w_hat, sigma_e_sq=sigma_e_sq,
                        T_sub=T_sub, N=N)


# ----------------------------------------------------------------------------
# Profile log-likelihood
# ----------------------------------------------------------------------------


def loglik_term(fit: SubsampleFit, method: MethodName) -> float:
    T_sub = fit.T_sub
    N = fit.N
    _, logdet_Sw = slogdet(fit.Sigma_w)
    log_sig_e = np.log(fit.sigma_e_sq)
    if method == "qmle":
        return -0.5 * T_sub * (logdet_Sw + N * log_sig_e)
    if method == "lam":
        return -0.5 * T_sub * (N * log_sig_e)
    if method == "var":
        return -0.5 * T_sub * logdet_Sw
    raise ValueError(f"Unknown method {method}")


# ----------------------------------------------------------------------------
# Contrast and estimator
# ----------------------------------------------------------------------------


def contrast_curve(Y: np.ndarray, X: np.ndarray, r: int, d: int,
                   method: MethodName = "qmle",
                   trim: float = 0.1, step: int = 1,
                   lam_Gam: float | None = None,
                   lam_A: float | None = None
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Compute D_T(k) = ell_1k + ell_kT - ell_1T over the trimmed range
    for a single method."""
    k_grid, D_all = all_contrasts_curve(Y, X, r, d, trim=trim, step=step,
                                         lam_Gam=lam_Gam, lam_A=lam_A,
                                         methods=(method,))
    return k_grid, D_all[method]


def all_contrasts_curve(Y: np.ndarray, X: np.ndarray, r: int, d: int,
                        trim: float = 0.1, step: int = 1,
                        lam_Gam: float | None = None,
                        lam_A: float | None = None,
                        methods: tuple = METHODS
                        ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute D_T(k) for ALL requested methods in a single pass.
    Each candidate k requires fitting two sub-samples; the resulting fits
    are scored by every method in `methods`. ~3x faster than calling
    contrast_curve once per method.
    """
    T = Y.shape[0]
    d_W = r + X.shape[1]
    lo = max(int(np.ceil(trim * T)), d_W + d + 2)
    hi = min(T - lo, T - d_W - d - 2)

    full = subsample_fit(Y, X, r, d, lam_Gam=lam_Gam, lam_A=lam_A)
    ell_full = {m: loglik_term(full, m) for m in methods}

    k_grid = np.arange(lo, hi, step)
    D_all = {m: np.empty(len(k_grid)) for m in methods}
    for i, k in enumerate(k_grid):
        f1 = subsample_fit(Y[:k], X[:k], r, d, lam_Gam=lam_Gam, lam_A=lam_A)
        f2 = subsample_fit(Y[k:], X[k:], r, d, lam_Gam=lam_Gam, lam_A=lam_A)
        for m in methods:
            D_all[m][i] = (loglik_term(f1, m) + loglik_term(f2, m)
                           - ell_full[m])
    return k_grid, D_all


def estimate_cp(Y: np.ndarray, X: np.ndarray, r: int, d: int,
                method: MethodName = "qmle",
                trim: float = 0.1, step: int = 1,
                **kwargs) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (eta_hat, k_grid, D)."""
    k_grid, D = contrast_curve(Y, X, r, d, method=method, trim=trim,
                                step=step, **kwargs)
    if len(D) == 0:
        return float("nan"), k_grid, D
    k_hat = k_grid[int(np.argmax(D))]
    return k_hat / Y.shape[0], k_grid, D


def estimate_cp_all_methods(Y: np.ndarray, X: np.ndarray, r: int, d: int,
                            trim: float = 0.1, step: int = 1,
                            methods: tuple = METHODS,
                            **kwargs) -> dict[str, float]:
    """Return {method -> eta_hat} for all requested methods in one pass."""
    k_grid, D_all = all_contrasts_curve(Y, X, r, d, trim=trim, step=step,
                                         methods=methods, **kwargs)
    if len(k_grid) == 0:
        return {m: float("nan") for m in methods}
    return {m: float(k_grid[int(np.argmax(D_all[m]))]) / Y.shape[0]
            for m in methods}


# ----------------------------------------------------------------------------
# Binary segmentation for multiple change points
# ----------------------------------------------------------------------------


def _bs_single(Y: np.ndarray, X: np.ndarray, r: int, d: int,
               a: int, b: int, method: MethodName,
               trim: float, step: int, **kwargs
               ) -> tuple[int | None, float]:
    """Return (k_hat, D_max) for a single-CP fit on segment [a:b),
    or (None, -inf) if the segment is too short."""
    Y_sub = Y[a:b]
    X_sub = X[a:b]
    T_sub = b - a
    d_W = r + X.shape[1]
    if T_sub < 2 * max(int(np.ceil(trim * T_sub)), d_W + d + 2):
        return None, float("-inf")
    k_grid, D = contrast_curve(Y_sub, X_sub, r, d, method=method,
                               trim=trim, step=step, **kwargs)
    if len(D) == 0:
        return None, float("-inf")
    idx = int(np.argmax(D))
    k_local = k_grid[idx]
    return a + k_local, float(D[idx])


def binary_segmentation(Y: np.ndarray, X: np.ndarray, r: int, d: int,
                        tau: float, method: MethodName = "qmle",
                        trim: float = 0.1, step: int = 1,
                        max_depth: int = 8, **kwargs) -> list[int]:
    """Standard binary segmentation with single-CP step from this module.

    Returns the sorted list of detected break indices k (in time units).
    Segments are kept splitting until either the recursion depth bound
    is reached or D_max <= tau.
    """
    T = Y.shape[0]
    detected: list[int] = []
    stack = [(0, T, 0)]
    while stack:
        a, b, depth = stack.pop()
        if depth >= max_depth:
            continue
        k_hat, D_max = _bs_single(Y, X, r, d, a, b, method, trim, step, **kwargs)
        if k_hat is None:
            continue
        if D_max <= tau:
            continue
        detected.append(k_hat)
        stack.append((a, k_hat, depth + 1))
        stack.append((k_hat, b, depth + 1))
    detected.sort()
    return detected


def calibrate_bs_threshold(Y_null: np.ndarray, X_null: np.ndarray,
                           r: int, d: int,
                           n_perm: int = 30, q: float = 0.95,
                           method: MethodName = "qmle",
                           trim: float = 0.1, step: int = 4,
                           rng: np.random.Generator | None = None,
                           **kwargs) -> float:
    """Empirical BS threshold via the maximum contrast under sign-flip
    permutations (a quick null calibration).

    Returns the `q`-quantile of max-k D_T over n_perm random sign flips
    on the rows of (Y, X).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    maxes = np.empty(n_perm)
    for s in range(n_perm):
        sign = rng.choice([-1.0, 1.0], size=Y_null.shape[0])
        Y_s = Y_null * sign[:, None]
        X_s = X_null * sign[:, None]
        _, D = contrast_curve(Y_s, X_s, r, d, method=method, trim=trim,
                              step=step, **kwargs)
        maxes[s] = D.max() if len(D) else 0.0
    return float(np.quantile(maxes, q))
