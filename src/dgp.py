"""dgp.py

Data-generating process for the Lin–Michailidis + Rohe–Zeng FAVAR
change-point Monte Carlo (post-rewrite framework).

Model
-----
    Y_t = Lam F_t + Gam X_t + e_t,         e_t ~ N(0, sigma_e^2 I_N)
    W_t = A_1 W_{t-1} + ... + A_d W_{t-d} + w_t,
    where W_t = (F_t', X_t')',   w_t has leptokurtic marginals.

Parameters
----------
    Lam  : (N, r)              loadings on latent factors
    Gam  : (N, p_X)            calibration on observed X
    A_list : list of (r+p_X, r+p_X)  sparse VAR lag matrices
    Sigma_w : (r+p_X, r+p_X)   innovation cov of w_t
    sigma_e_sq : float         idiosyncratic noise variance
    factor_df : int            t-distribution dof for w_t marginals (df=5 → kurtosis 6)

Five Cases for the break
------------------------
    A : Lambda-only break (loadings shift, Gam and A stay)
    B : A-only break      (sparse VAR shifts, loadings/calibration stay)
    C : Gamma-only break  (calibration shifts)
    D : Joint             (Lam, Gam, A all shift)
    E : Signed-permutation null  — Lam' = Lam P, Gam' = Gam,
        A' = diag(P, I)^T A diag(P, I) ; equivalent to a relabel of
        latent factors, so omega_T = 0 by Lemma 1 (Varimax identification).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.linalg import qr, solve


CaseName = Literal["A", "B", "C", "D", "E"]


# ----------------------------------------------------------------------------
# Parameter container
# ----------------------------------------------------------------------------


@dataclass
class FAVARParams:
    """A single-regime parameter set."""
    Lam: np.ndarray        # (N, r)
    Gam: np.ndarray        # (N, p_X)
    A_list: list           # length d, each (r+p_X, r+p_X)
    Sigma_w: np.ndarray    # (r+p_X, r+p_X)
    sigma_e_sq: float

    @property
    def N(self) -> int:
        return self.Lam.shape[0]

    @property
    def r(self) -> int:
        return self.Lam.shape[1]

    @property
    def p_X(self) -> int:
        return self.Gam.shape[1]

    @property
    def d(self) -> int:
        return len(self.A_list)

    @property
    def d_W(self) -> int:
        return self.r + self.p_X


# ----------------------------------------------------------------------------
# Helpers: draws of sparse matrices, stable VAR, stationary covariance
# ----------------------------------------------------------------------------


def _draw_sparse_matrix(shape, sparsity_density: float, scale: float,
                        rng: np.random.Generator) -> np.ndarray:
    """Sparse matrix: each entry is nonzero w.p. sparsity_density,
    drawn from N(0, scale^2). Returns a dense ndarray."""
    M = np.zeros(shape)
    mask = rng.uniform(size=shape) < sparsity_density
    M[mask] = rng.standard_normal(size=mask.sum()) * scale
    return M


def _draw_sparse_stable_var(d_W: int, d: int, rho_bar: float,
                            density: float, rng: np.random.Generator,
                            max_tries: int = 30) -> list:
    """Draw a length-`d` list of sparse (d_W x d_W) lag matrices whose
    companion matrix has spectral radius in (0.5, 0.95) * rho_bar.

    Redraws if the candidate companion is (near-)nilpotent — that would
    drive the rescaling factor to infinity.
    """
    # For very small d_W the requested density may yield a near-nilpotent
    # matrix in expectation; raise the floor to keep the draw well-conditioned.
    eff_density = max(density, 3.0 / (d_W * d_W))
    for _ in range(max_tries):
        A_list = [_draw_sparse_matrix((d_W, d_W), eff_density, 1.0, rng)
                  for _ in range(d)]
        comp = _companion_matrix(A_list)
        sr = float(np.max(np.abs(np.linalg.eigvals(comp))))
        if sr >= 0.1:
            break
    else:
        # Fallback: dense Gaussian draw to guarantee non-degeneracy
        A_list = [rng.standard_normal((d_W, d_W)) for _ in range(d)]
        comp = _companion_matrix(A_list)
        sr = float(np.max(np.abs(np.linalg.eigvals(comp))))
    target = rho_bar * rng.uniform(0.5, 0.95)
    scale = target / sr
    return [A * scale for A in A_list]


def _companion_matrix(A_list: list) -> np.ndarray:
    """Build the (d_W * d, d_W * d) companion matrix for VAR(d)."""
    d_W = A_list[0].shape[0]
    d = len(A_list)
    if d == 1:
        return A_list[0].copy()
    C = np.zeros((d_W * d, d_W * d))
    C[:d_W] = np.hstack(A_list)
    C[d_W:, :-d_W] = np.eye(d_W * (d - 1))
    return C


def _stationary_cov_companion(A_list: list, Sigma_w: np.ndarray) -> np.ndarray:
    """Return the stationary covariance of the companion state by solving
    a discrete Lyapunov equation, then extract the top-left block.

    Returns the (d_W, d_W) stationary cov of W_t.
    """
    comp = _companion_matrix(A_list)
    d_W = A_list[0].shape[0]
    d = len(A_list)
    dim = d_W * d
    # Embed Sigma_w into the companion-state innovation cov
    Sigma_comp = np.zeros((dim, dim))
    Sigma_comp[:d_W, :d_W] = Sigma_w
    # Solve vec(G) = (I - kron(C,C))^{-1} vec(Sigma_comp)
    kron = np.kron(comp, comp)
    vec_G = solve(np.eye(dim * dim) - kron, Sigma_comp.reshape(-1))
    G = vec_G.reshape(dim, dim)
    G = 0.5 * (G + G.T)
    return G[:d_W, :d_W]


def _draw_signed_permutation(r: int, rng: np.random.Generator) -> np.ndarray:
    """Random signed permutation matrix in {-1, 0, 1}^{r x r}."""
    perm = rng.permutation(r)
    signs = rng.choice([-1, 1], size=r)
    P = np.zeros((r, r))
    for i in range(r):
        P[i, perm[i]] = signs[i]
    return P


# ----------------------------------------------------------------------------
# Draw one regime
# ----------------------------------------------------------------------------


def draw_regime(N: int, r: int, p_X: int, d: int,
                rho_bar: float = 0.6,
                s_A_density: float = 0.2,
                s_Gam_density: float = 0.1,
                sigma_e_sq: float = 1.0,
                rng: np.random.Generator | None = None) -> FAVARParams:
    """Draw one regime's parameters.

    Lam : orthonormal columns scaled by sqrt(N) so Lam'Lam/N = I_r.
    Gam : sparse, density `s_Gam_density`, entries ~ N(0, 1).
    A_list : sparse VAR(d), companion spectral radius <= rho_bar.
    Sigma_w : full-rank PD, drawn as M M' + 0.5 I.
    sigma_e_sq : scalar idiosyncratic variance.
    """
    if rng is None:
        rng = np.random.default_rng()
    d_W = r + p_X
    M = rng.standard_normal((N, r))
    Q, _ = qr(M)
    Lam = Q * np.sqrt(N)
    Gam = _draw_sparse_matrix((N, p_X), s_Gam_density, scale=1.0, rng=rng)
    A_list = _draw_sparse_stable_var(d_W, d, rho_bar, s_A_density, rng)
    M2 = rng.standard_normal((d_W, d_W))
    Sigma_w = M2 @ M2.T + 0.5 * np.eye(d_W)
    return FAVARParams(Lam=Lam, Gam=Gam, A_list=A_list,
                       Sigma_w=Sigma_w, sigma_e_sq=sigma_e_sq)


# ----------------------------------------------------------------------------
# Build (R1, R2) for each Case
# ----------------------------------------------------------------------------


def _scale_break_block(B1: np.ndarray, B2_raw: np.ndarray, eps: float) -> np.ndarray:
    return (1 - eps) * B1 + eps * B2_raw


def _scale_break(R1: FAVARParams, R2_raw: FAVARParams, eps: float) -> FAVARParams:
    """Linearly interpolate R2_raw toward R1 by eps in (0, 1]."""
    return FAVARParams(
        Lam=_scale_break_block(R1.Lam, R2_raw.Lam, eps),
        Gam=_scale_break_block(R1.Gam, R2_raw.Gam, eps),
        A_list=[_scale_break_block(R1.A_list[k], R2_raw.A_list[k], eps)
                for k in range(len(R1.A_list))],
        Sigma_w=R1.Sigma_w,                # break does not touch noise cov
        sigma_e_sq=R1.sigma_e_sq,
    )


def make_dgp(case: CaseName, N: int, r: int, p_X: int, d: int,
             eps: float = 1.0, rho_bar: float = 0.6,
             rng: np.random.Generator | None = None
             ) -> tuple[FAVARParams, FAVARParams]:
    """Build (R1, R2) for the requested Case.

    eps in (0, 1] scales the break magnitude (1.0 = full draw, smaller = vanishing).
    """
    if rng is None:
        rng = np.random.default_rng()
    R1 = draw_regime(N, r, p_X, d, rho_bar=rho_bar, rng=rng)
    R2_raw = draw_regime(N, r, p_X, d, rho_bar=rho_bar, rng=rng)

    if case == "A":
        R2 = FAVARParams(Lam=R2_raw.Lam, Gam=R1.Gam, A_list=R1.A_list,
                         Sigma_w=R1.Sigma_w, sigma_e_sq=R1.sigma_e_sq)
    elif case == "B":
        R2 = FAVARParams(Lam=R1.Lam, Gam=R1.Gam, A_list=R2_raw.A_list,
                         Sigma_w=R1.Sigma_w, sigma_e_sq=R1.sigma_e_sq)
    elif case == "C":
        R2 = FAVARParams(Lam=R1.Lam, Gam=R2_raw.Gam, A_list=R1.A_list,
                         Sigma_w=R1.Sigma_w, sigma_e_sq=R1.sigma_e_sq)
    elif case == "D":
        R2 = FAVARParams(Lam=R2_raw.Lam, Gam=R2_raw.Gam, A_list=R2_raw.A_list,
                         Sigma_w=R1.Sigma_w, sigma_e_sq=R1.sigma_e_sq)
    elif case == "E":
        # Signed-permutation null: Λ' = Λ P, Γ' = Γ,
        # A' = diag(P, I)^T A diag(P, I), Σ_w' = diag(P,I)^T Σ_w diag(P,I).
        P = _draw_signed_permutation(r, rng)
        Ptil = np.zeros((R1.d_W, R1.d_W))
        Ptil[:r, :r] = P
        Ptil[r:, r:] = np.eye(p_X)
        Lam2 = R1.Lam @ P
        A_list2 = [Ptil.T @ A @ Ptil for A in R1.A_list]
        Sigma_w2 = Ptil.T @ R1.Sigma_w @ Ptil
        R2 = FAVARParams(Lam=Lam2, Gam=R1.Gam, A_list=A_list2,
                         Sigma_w=Sigma_w2, sigma_e_sq=R1.sigma_e_sq)
    else:
        raise ValueError(f"Unknown Case: {case}")

    if eps < 1.0 and case != "E":
        R2 = _scale_break(R1, R2, eps)
    return R1, R2


# ----------------------------------------------------------------------------
# Sample (Y, X) under a single regime
# ----------------------------------------------------------------------------


def _draw_leptokurtic(shape, df: float, rng: np.random.Generator) -> np.ndarray:
    """Standardised t-distributed innovations: shape `shape`, df>2,
    rescaled so each coordinate has unit variance."""
    raw = rng.standard_t(df, size=shape)
    # standard_t with df=k has variance k/(k-2); standardise.
    scale = np.sqrt(df / (df - 2.0))
    return raw / scale


def _matrix_sqrt_psd(M: np.ndarray) -> np.ndarray:
    """Symmetric PSD square root via eig decomposition."""
    M = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(M)
    vals = np.maximum(vals, 0.0)
    return (vecs * np.sqrt(vals)) @ vecs.T


def sample_one_regime_W(T_seg: int, R: FAVARParams,
                        W0_history: np.ndarray | None,
                        factor_df: float,
                        rng: np.random.Generator) -> np.ndarray:
    """Sample (W_1, ..., W_{T_seg}) under regime R for one segment.

    W0_history : (d, d_W) array of the last `d` observations preceding
                 the segment (oldest first), or None to draw from stationary
                 distribution.
    factor_df : t-distribution dof for innovation w_t (leptokurtic).

    Returns W of shape (T_seg, d_W).
    """
    d_W = R.d_W
    d = R.d
    L = _matrix_sqrt_psd(R.Sigma_w)
    # Pre-history: d rows
    if W0_history is None:
        # Approximate draw from stationary distribution via Gaussian
        Sigma_W_stat = _stationary_cov_companion(R.A_list, R.Sigma_w)
        L_stat = _matrix_sqrt_psd(Sigma_W_stat)
        W_hist = (rng.standard_normal((d, d_W)) @ L_stat.T)
    else:
        assert W0_history.shape == (d, d_W)
        W_hist = W0_history.copy()
    # Roll forward
    W = np.empty((T_seg, d_W))
    z = _draw_leptokurtic((T_seg, d_W), df=factor_df, rng=rng)
    w = z @ L.T                            # (T_seg, d_W)
    state = list(W_hist)                   # length d (oldest first)
    for t in range(T_seg):
        mean = np.zeros(d_W)
        for ell in range(d):
            # A_list[ell] multiplies the lag-(ell+1) state
            mean = mean + R.A_list[ell] @ state[d - 1 - ell]
        W[t] = mean + w[t]
        state.pop(0)
        state.append(W[t])
    return W


def sample_data(R1: FAVARParams, R2: FAVARParams, T: int, eta: float,
                factor_df: float = 5.0,
                rng: np.random.Generator | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
    """Sample (Y, X) from a FAVAR with a break at floor(eta*T).

    Returns
    -------
    Y : (T, N) panel
    X : (T, p_X) observed
    """
    if rng is None:
        rng = np.random.default_rng()
    assert R1.r == R2.r and R1.p_X == R2.p_X and R1.d == R2.d
    assert R1.N == R2.N
    N, r, p_X, d = R1.N, R1.r, R1.p_X, R1.d
    d_W = R1.d_W
    t_break = int(np.floor(eta * T))
    # Segment 1
    W1 = sample_one_regime_W(t_break, R1, None, factor_df, rng)
    # Segment 2 — pass last d rows of W1 as history
    hist = W1[-d:] if t_break >= d else np.vstack([
        np.zeros((d - t_break, d_W)) if t_break > 0 else np.zeros((d, d_W)),
        W1
    ])
    W2 = sample_one_regime_W(T - t_break, R2, hist, factor_df, rng)
    W = np.vstack([W1, W2])

    F = W[:, :r]
    X = W[:, r:]

    # Y = Lam F + Gam X + e   with regime-specific (Lam, Gam)
    Y = np.empty((T, N))
    e_std = np.sqrt(R1.sigma_e_sq)
    e = rng.standard_normal((T, N)) * e_std
    Y[:t_break] = F[:t_break] @ R1.Lam.T + X[:t_break] @ R1.Gam.T + e[:t_break]
    Y[t_break:] = F[t_break:] @ R2.Lam.T + X[t_break:] @ R2.Gam.T + e[t_break:]
    return Y, X


# ----------------------------------------------------------------------------
# Convenience: regime gap omega_T per Assumption (ass:break-magnitude)
# ----------------------------------------------------------------------------


def omega_gap(R1: FAVARParams, R2: FAVARParams,
              align_permutation: bool = True) -> float:
    """omega_T = max( ||ΔΛ||_F/√N, ||ΔΓ||_F/√N, max_ell ||ΔA_ell||_F ),
    optionally taking the minimum over signed permutations of factor labels
    in R2 (so that signed-permutation nulls give omega_T = 0).

    Set align_permutation=False to get the raw (unaligned) gap.
    """
    if align_permutation:
        R2 = align_factor_labels(R2, R1.Lam)
    N = R1.N
    a = np.linalg.norm(R2.Lam - R1.Lam, ord="fro") / np.sqrt(N)
    b = np.linalg.norm(R2.Gam - R1.Gam, ord="fro") / np.sqrt(N)
    c = max(np.linalg.norm(R2.A_list[ell] - R1.A_list[ell], ord="fro")
            for ell in range(R1.d))
    return float(max(a, b, c))


def align_factor_labels(R: FAVARParams, Lam_target: np.ndarray) -> FAVARParams:
    """Apply the signed permutation P of factor coordinates that minimises
    ||R.Lam @ P - Lam_target||_F. Returns a new FAVARParams with
    (Λ P, Γ, P̃^T A P̃, P̃^T Σ_w P̃) where P̃ = diag(P, I_pX)."""
    from scipy.optimize import linear_sum_assignment
    r = R.r
    # Cost matrix C[i, j] = - max over sign of  <Lam_target[:, i], R.Lam[:, j] * sign>
    M = Lam_target.T @ R.Lam               # (r, r)
    # Best assignment with sign: cost = - |M[i, j]|, sign = sign(M[i, j]).
    row_ind, col_ind = linear_sum_assignment(-np.abs(M))
    P = np.zeros((r, r))
    for i, j in zip(row_ind, col_ind):
        P[j, i] = np.sign(M[i, j]) if M[i, j] != 0 else 1.0
    Ptil = np.zeros((R.d_W, R.d_W))
    Ptil[:r, :r] = P
    Ptil[r:, r:] = np.eye(R.p_X)
    return FAVARParams(
        Lam=R.Lam @ P,
        Gam=R.Gam,
        A_list=[Ptil.T @ A @ Ptil for A in R.A_list],
        Sigma_w=Ptil.T @ R.Sigma_w @ Ptil,
        sigma_e_sq=R.sigma_e_sq,
    )
