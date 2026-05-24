"""
verify_lemma_a2.py

Numerical verification of the path-length lower bound
(Proposition A.1) and the population peak (Lemma A.2) for the
FAVAR Ω-tensor CPD paper (Route 4 formulation).

The detection target is the rotation-invariant response-covariance
tensor
    Omega_h(R) = Lambda Phi^h Sigma_v (Phi^h)^T Lambda^T
(an N x N PSD matrix at each horizon h). Cholesky factors are
not used. This sidesteps the basis-alignment issues that
contaminated the original Psi_h = Lambda Phi^h chol(Sigma_v)
formulation.

For random draws of two regime parameter sets
    (Lambda^(1), Phi^(1), Sigma_v^(1))
    (Lambda^(2), Phi^(2), Sigma_v^(2))
this script:

  1. Builds the blended population objects
        Sigma_X_bar(alpha), Lambda_bar(alpha), Phi_bar(alpha),
        Sigma_v_bar(alpha), Omega_bar(alpha)
     on an alpha grid in [0, 1]. (No Cholesky factor.)

  2. Reports the *straightness ratio*
        rho_straight(R1, R2) :=
            sup_alpha || d(Omega_bar)/d_alpha - Delta_Omega ||_H
            / || Delta_Omega ||_H
     where Delta_Omega = Omega^(1) - Omega^(2). The straightness
     inequality (eq:straightness in the paper) requires
     rho_straight < 1.

  3. Reports the *path-length ratio*
        rho_path(R1, R2) :=
            min_{alpha != beta}
                || Omega_bar(alpha) - Omega_bar(beta) ||_H^2
                / ((alpha - beta)^2 * || Delta_Omega ||_H^2)
     which should equal c_star in Proposition A.1.

  4. Reports the *population contrast peak location* eta_hat
        = argmax_s s(1-s) || Omega_bar(alpha_1(s)) - Omega_bar(alpha_2(s)) ||_H^2
     and compares it to the true eta passed in. Because Omega is
     rotation-invariant, basis-alignment artifacts seen in the
     original Cholesky-IRF script should disappear.

Run:
    python3 src/verify_lemma_a2.py

Optional flags:
    --reps     number of regime draws (default 50)
    --N        cross-section size (default 200)
    --r        number of latent factors (default 3)
    --K        number of observable variables (default 1)
    --H        IRF horizon (default 12)
    --eta      true change-point fraction (default 0.4)
    --seed     RNG seed (default 42)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from numpy.linalg import eigh, inv, solve


# ---------- Case helpers ----------------------------------------------------


@dataclass
class RegimeParams:
    Lam: np.ndarray         # (N, d_z) loadings
    Phi: np.ndarray         # (d_z, d_z) VAR transition
    Sigma_v: np.ndarray     # (d_z, d_z) innovation covariance
    Gamma_0: np.ndarray     # (d_z, d_z) stationary autocov at lag 0
    Gamma_1: np.ndarray     # (d_z, d_z) stationary autocov at lag 1


def stable_var_coefficient(d: int, rho_bar: float, rng: np.random.Generator) -> np.ndarray:
    """Draw a VAR(1) coefficient whose spectral radius is in (0.5, 0.95) * rho_bar."""
    M = rng.standard_normal((d, d))
    eig = np.linalg.eigvals(M)
    sr = max(np.max(np.abs(eig)), 1e-12)
    target_sr = rho_bar * rng.uniform(0.5, 0.95)
    return M * (target_sr / sr)


def stationary_cov(Phi: np.ndarray, Sigma_v: np.ndarray) -> np.ndarray:
    """Solve discrete Lyapunov: Gamma_0 = Phi Gamma_0 Phi^T + Sigma_v."""
    d = Phi.shape[0]
    kron = np.kron(Phi, Phi)
    rhs = Sigma_v.reshape(-1)
    vec_G = solve(np.eye(d * d) - kron, rhs)
    G = vec_G.reshape(d, d)
    return 0.5 * (G + G.T)


def draw_regime(N: int, r: int, K: int, rho_bar: float,
                rng: np.random.Generator) -> RegimeParams:
    d_z = r + K
    # Loadings: orthonormal columns scaled by sqrt(N), so Lam'Lam/N = I.
    M = rng.standard_normal((N, d_z))
    Q, _ = np.linalg.qr(M)
    Lam = Q * np.sqrt(N)
    Phi = stable_var_coefficient(d_z, rho_bar, rng)
    A = rng.standard_normal((d_z, d_z))
    Sigma_v = A @ A.T + 0.5 * np.eye(d_z)
    Gamma_0 = stationary_cov(Phi, Sigma_v)
    Gamma_1 = Phi @ Gamma_0
    return RegimeParams(Lam=Lam, Phi=Phi, Sigma_v=Sigma_v,
                        Gamma_0=Gamma_0, Gamma_1=Gamma_1)


# ---------- Blended quantities --------------------------------------------


def blended_params(alpha: float, R1: RegimeParams, R2: RegimeParams,
                   Sigma_e_diag: float = 1.0) -> dict:
    """Compute (Lam_bar, Phi_bar, Sigma_v_bar, sigma_e_sq_bar) at mixing
    fraction alpha.

    The blended loadings come from the top-r eigenvectors of the
    blended cross-section covariance Sigma_X_bar. They are determined
    only up to a within-block rotation, but Ω_h = Lam C Lam^T is
    invariant to such rotations.

    sigma_e_sq_bar = (1/N) * sum of bottom (N - d_z) eigenvalues of
    Sigma_X_bar -- the variance NOT captured by the top-d_z PCA
    subspace. Equals tr(Sigma_e)/N in the pure-regime limit (since
    PCA captures the rank-d_z factor part exactly) but is larger when
    sub-samples straddle a Λ break (because PCA underfits the
    combined factor structure).
    """
    N, d_z = R1.Lam.shape
    Sigma_e = Sigma_e_diag * np.eye(N)
    Sigma_X_bar = (
        alpha * R1.Lam @ R1.Gamma_0 @ R1.Lam.T
        + (1 - alpha) * R2.Lam @ R2.Gamma_0 @ R2.Lam.T
        + Sigma_e
    )
    Sigma_X_bar = 0.5 * (Sigma_X_bar + Sigma_X_bar.T)

    vals, vecs = eigh(Sigma_X_bar)  # ascending
    order = np.argsort(vals)[::-1]  # descending
    Lam_bar = vecs[:, order[:d_z]] * np.sqrt(N)
    # The "missed" cross-section variance
    sigma_e_sq_bar = vals[order[d_z:]].sum() / N

    Gamma_0_bar = alpha * R1.Gamma_0 + (1 - alpha) * R2.Gamma_0
    Gamma_1_bar = alpha * R1.Gamma_1 + (1 - alpha) * R2.Gamma_1
    Phi_bar = Gamma_1_bar @ inv(Gamma_0_bar)

    Sigma_v_bar = Gamma_0_bar - Gamma_1_bar @ inv(Gamma_0_bar) @ Gamma_1_bar.T
    Sigma_v_bar = 0.5 * (Sigma_v_bar + Sigma_v_bar.T)

    return {"Lam": Lam_bar, "Phi": Phi_bar, "Sigma_v": Sigma_v_bar,
            "sigma_e_sq": sigma_e_sq_bar}


def loglik_qmle(params: dict, N: int) -> float:
    """Profile-QMLE log-likelihood for one sub-sample (per unit T),
    up to additive constants.

        ell*(alpha) = -0.5 * [log|Sigma_v(alpha)| + N * log sigma_e_sq(alpha)]

    The first term comes from the factor-VAR transition layer and
    detects Φ, Σ_v breaks. The second term comes from the measurement
    layer and detects Λ breaks (via PCA underfitting on mixed samples).
    """
    Sigma_v = params["Sigma_v"]
    sig_e_sq = params["sigma_e_sq"]
    _, logdet_Sv = np.linalg.slogdet(Sigma_v)
    return -0.5 * (logdet_Sv + N * np.log(max(sig_e_sq, 1e-12)))


def likelihood_contrast(R1: RegimeParams, R2: RegimeParams,
                        eta: float, s_grid: np.ndarray, N: int,
                        n_alpha_fine: int = 201) -> np.ndarray:
    """Profile-QMLE contrast D_lik(s) for change-point detection.

      D_lik(s) = s * ell*(alpha_1(s)) + (1-s) * ell*(alpha_2(s))
                  - ell*(alpha_full)

    where alpha_full is computed for the whole [1:T] window so D_lik
    is symmetric around the no-break baseline. We MAXIMIZE D_lik to
    locate the change point.
    """
    fine_grid = np.linspace(0.0, 1.0, n_alpha_fine)
    ell_grid = np.empty(n_alpha_fine)
    for i, a in enumerate(fine_grid):
        params = blended_params(a, R1, R2)
        ell_grid[i] = loglik_qmle(params, N)

    def ell_at(a: float) -> float:
        idx_lo = np.searchsorted(fine_grid, a) - 1
        idx_lo = max(0, min(idx_lo, n_alpha_fine - 2))
        a_lo, a_hi = fine_grid[idx_lo], fine_grid[idx_lo + 1]
        w = (a - a_lo) / (a_hi - a_lo) if a_hi > a_lo else 0.0
        return (1 - w) * ell_grid[idx_lo] + w * ell_grid[idx_lo + 1]

    # The full-sample [1:T] mixing fraction equals eta itself
    # (the long-run share of regime 1 in the full window).
    ell_full = ell_at(eta)

    D = np.empty_like(s_grid)
    for k, s in enumerate(s_grid):
        a1, a2 = mix_fractions(s, eta)
        D[k] = s * ell_at(a1) + (1 - s) * ell_at(a2) - ell_full
    return D


def omega_tensor(params: dict, H: int) -> np.ndarray:
    """Return Omega[h, :, :] = Lam Phi^h Sigma_v (Phi^h)^T Lam^T,
    h = 0,...,H. Each Omega[h] is N x N symmetric PSD."""
    Lam, Phi, Sigma_v = params["Lam"], params["Phi"], params["Sigma_v"]
    N, d_z = Lam.shape
    Omega = np.empty((H + 1, N, N))
    Phi_h = np.eye(d_z)
    for h in range(H + 1):
        C_h = Phi_h @ Sigma_v @ Phi_h.T  # factor-side cov, d_z x d_z
        Omega[h] = Lam @ C_h @ Lam.T
        Phi_h = Phi_h @ Phi
    return Omega


def H_norm_sq(Omega_tens: np.ndarray,
              weights: np.ndarray | None = None) -> float:
    """Hilbert-space squared norm with 1/N^2 rescaling and optional
    horizon weights.

    Omega_tens has shape (H+1, N, N). If weights is None, uniform
    weights are used. Otherwise weights[h] is multiplied into the
    Frobenius squared norm at horizon h before summing.
    """
    H_plus_1, N, _ = Omega_tens.shape
    sq_per_h = np.sum(Omega_tens ** 2, axis=(1, 2)) / (N * N)
    if weights is None:
        return float(sq_per_h.sum() / H_plus_1)
    return float(np.dot(weights, sq_per_h))


def H_norm(Omega_tens: np.ndarray,
           weights: np.ndarray | None = None) -> float:
    return float(np.sqrt(H_norm_sq(Omega_tens, weights)))


def build_weights(H: int, w0: float) -> np.ndarray:
    """Weights w_0=w0, w_h = (1-w0)/H uniform across h=1..H.

    Returns array of length H+1 summing to 1.
    """
    w = np.empty(H + 1)
    w[0] = w0
    if H > 0:
        w[1:] = (1.0 - w0) / H
    return w


# ---------- Verification routines -----------------------------------------


def compute_omega_path(R1: RegimeParams, R2: RegimeParams,
                       alpha_grid: np.ndarray, H: int) -> np.ndarray:
    """Compute Omega_bar(alpha) for alpha in alpha_grid. No alignment
    needed since Omega is rotation-invariant."""
    N = R1.Lam.shape[0]
    Omegas = np.empty((len(alpha_grid), H + 1, N, N))
    for i, a in enumerate(alpha_grid):
        params = blended_params(a, R1, R2)
        Omegas[i] = omega_tensor(params, H)
    return Omegas


def straightness_ratio(Omegas: np.ndarray, alpha_grid: np.ndarray,
                       weights: np.ndarray | None = None) -> float:
    """sup_alpha || d Omega/d alpha - Delta_Omega ||_H / || Delta_Omega ||_H."""
    Delta_Om = Omegas[-1] - Omegas[0]
    chord_norm = H_norm(Delta_Om, weights)
    if chord_norm < 1e-12:
        return float("nan")
    deviations = []
    for i in range(1, len(alpha_grid) - 1):
        dom = (Omegas[i + 1] - Omegas[i - 1]) / (alpha_grid[i + 1] - alpha_grid[i - 1])
        deviations.append(H_norm(dom - Delta_Om, weights) / chord_norm)
    return float(np.max(deviations))


def path_length_ratio(Omegas: np.ndarray, alpha_grid: np.ndarray,
                      weights: np.ndarray | None = None) -> float:
    """min_{i != j} || Omega(a_i) - Omega(a_j) ||_H^2
        / ((a_i - a_j)^2 * || Delta_Omega ||_H^2)."""
    Delta_Om = Omegas[-1] - Omegas[0]
    chord_sq = H_norm_sq(Delta_Om, weights)
    if chord_sq < 1e-12:
        return float("nan")
    n = len(alpha_grid)
    worst = float("inf")
    for i in range(n):
        for j in range(i + 1, n):
            denom = (alpha_grid[j] - alpha_grid[i]) ** 2 * chord_sq
            numer = H_norm_sq(Omegas[j] - Omegas[i], weights)
            ratio = numer / denom
            if ratio < worst:
                worst = ratio
    return worst


def mix_fractions(s: float, eta: float) -> tuple[float, float]:
    """Pre-break fractions in [1:sT] and [sT+1:T]."""
    if s <= eta:
        alpha1 = 1.0
        alpha2 = (eta - s) / (1 - s) if s < 1 else 0.0
    else:
        alpha1 = eta / s
        alpha2 = 0.0
    return alpha1, alpha2


def population_contrast(R1: RegimeParams, R2: RegimeParams,
                        eta: float, s_grid: np.ndarray, H: int,
                        n_alpha_fine: int = 201,
                        weights: np.ndarray | None = None) -> np.ndarray:
    """D(s) = s(1-s) || Omega_bar(alpha_1(s)) - Omega_bar(alpha_2(s)) ||_H^2.

    Omega is rotation-invariant so no basis alignment is needed.
    We precompute Omega_bar on a fine alpha grid and interpolate.
    Optional horizon weights apply to the H-norm.
    """
    fine_grid = np.linspace(0.0, 1.0, n_alpha_fine)
    Omegas = compute_omega_path(R1, R2, fine_grid, H)

    def omega_at(a: float) -> np.ndarray:
        idx_lo = np.searchsorted(fine_grid, a) - 1
        idx_lo = max(0, min(idx_lo, n_alpha_fine - 2))
        a_lo, a_hi = fine_grid[idx_lo], fine_grid[idx_lo + 1]
        w = (a - a_lo) / (a_hi - a_lo) if a_hi > a_lo else 0.0
        return (1 - w) * Omegas[idx_lo] + w * Omegas[idx_lo + 1]

    D = np.empty_like(s_grid)
    for k, s in enumerate(s_grid):
        a1, a2 = mix_fractions(s, eta)
        D[k] = s * (1 - s) * H_norm_sq(omega_at(a1) - omega_at(a2), weights)
    return D


# ---------- Main ----------------------------------------------------------


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--N", type=int, default=200)
    p.add_argument("--r", type=int, default=3)
    p.add_argument("--K", type=int, default=1)
    p.add_argument("--H", type=int, default=12)
    p.add_argument("--eta", type=float, default=0.4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rho-bar", type=float, default=0.85)
    p.add_argument("--n-alpha", type=int, default=21)
    p.add_argument("--n-s", type=int, default=41)
    p.add_argument("--cp-min", type=float, default=0.1)
    p.add_argument("--break-mode", choices=["all", "lambda", "phi", "sigma_v"],
                   default="all",
                   help="Which subset of (Lambda, Phi, Sigma_v) breaks. "
                        "Other components are shared between regimes.")
    p.add_argument("--shared-lambda-span", action="store_true",
                   help="When set, both regimes use loadings drawn from the "
                        "same r-dim factor span (loadings differ only by a "
                        "right-multiplied orthogonal matrix).")
    p.add_argument("--w0", type=float, default=None,
                   help="Weight on horizon h=0 in the Hilbert norm. "
                        "Weights w_h = (1-w0)/H for h>=1. "
                        "Default: None = uniform weights w_h = 1/(H+1).")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    alpha_grid = np.linspace(0.0, 1.0, args.n_alpha)
    s_grid = np.linspace(args.cp_min, 1 - args.cp_min, args.n_s)

    weights = build_weights(args.H, args.w0) if args.w0 is not None else None
    weight_desc = (f"w0={args.w0:.4f}, w_h={(1-args.w0)/args.H:.4f} for h>=1"
                   if weights is not None else "uniform")

    print(f"=== verify_lemma_a2 ===")
    print(f"N={args.N}, r={args.r}, K={args.K}, H={args.H}, "
          f"eta={args.eta}, reps={args.reps}, break_mode={args.break_mode}")
    print(f"horizon weights: {weight_desc}")
    print()

    straightness_vals = []
    path_ratios = []
    peak_errors = []
    relative_peak = []
    # Likelihood contrast diagnostics
    lik_peak_errors = []
    lik_relative_peak = []

    for _ in range(args.reps):
        R1 = draw_regime(args.N, args.r, args.K, args.rho_bar, rng)
        R2 = draw_regime(args.N, args.r, args.K, args.rho_bar, rng)
        if args.shared_lambda_span:
            # Replace R2's loadings with R1's column space rotated by a
            # random orthogonal matrix (so the spans coincide but the
            # loadings differ).
            d_z = R1.Lam.shape[1]
            G = rng.standard_normal((d_z, d_z))
            Q, _ = np.linalg.qr(G)
            R2 = RegimeParams(Lam=R1.Lam @ Q, Phi=R2.Phi, Sigma_v=R2.Sigma_v,
                              Gamma_0=R2.Gamma_0, Gamma_1=R2.Gamma_1)
        # Apply break_mode: copy non-breaking components from R1 to R2
        if args.break_mode in ("lambda",):
            R2 = RegimeParams(Lam=R2.Lam, Phi=R1.Phi, Sigma_v=R1.Sigma_v,
                              Gamma_0=R1.Gamma_0, Gamma_1=R1.Gamma_1)
        elif args.break_mode == "phi":
            G0 = stationary_cov(R2.Phi, R1.Sigma_v)
            R2 = RegimeParams(Lam=R1.Lam, Phi=R2.Phi, Sigma_v=R1.Sigma_v,
                              Gamma_0=G0, Gamma_1=R2.Phi @ G0)
        elif args.break_mode == "sigma_v":
            G0 = stationary_cov(R1.Phi, R2.Sigma_v)
            R2 = RegimeParams(Lam=R1.Lam, Phi=R1.Phi, Sigma_v=R2.Sigma_v,
                              Gamma_0=G0, Gamma_1=R1.Phi @ G0)
        # else "all": leave R2 untouched

        Omegas = compute_omega_path(R1, R2, alpha_grid, args.H)
        chord_norm = H_norm(Omegas[-1] - Omegas[0], weights)

        if chord_norm < 1e-8:
            continue  # degenerate draw

        rs = straightness_ratio(Omegas, alpha_grid, weights)
        rp = path_length_ratio(Omegas, alpha_grid, weights)
        straightness_vals.append(rs)
        path_ratios.append(rp)

        D = population_contrast(R1, R2, args.eta, s_grid, args.H,
                                weights=weights)
        s_hat = s_grid[int(np.argmax(D))]
        peak_errors.append(abs(s_hat - args.eta))
        # Diagnostic: D(eta) relative to D(s_hat)
        # (if close to 1, it's a discretization issue; otherwise real)
        eta_idx = int(np.argmin(np.abs(s_grid - args.eta)))
        relative_peak.append(D[eta_idx] / max(D.max(), 1e-12))

        # Likelihood contrast in parallel
        D_lik = likelihood_contrast(R1, R2, args.eta, s_grid, args.N)
        s_hat_lik = s_grid[int(np.argmax(D_lik))]
        lik_peak_errors.append(abs(s_hat_lik - args.eta))
        D_lik_max = max(D_lik.max(), 1e-12)
        lik_relative_peak.append(D_lik[eta_idx] / D_lik_max)

    sv = np.array(straightness_vals)
    pr = np.array(path_ratios)
    pe = np.array(peak_errors)

    print("Straightness ratio  rho_straight (want < 1):")
    print(f"  mean = {sv.mean():.4f}, median = {np.median(sv):.4f}, "
          f"max = {sv.max():.4f}, frac<1 = {(sv < 1).mean():.3f}")
    print()
    print("Path-length ratio  c_star (want > 0):")
    print(f"  mean = {pr.mean():.4f}, median = {np.median(pr):.4f}, "
          f"min = {pr.min():.4f}, frac>0 = {(pr > 1e-4).mean():.3f}")
    print()
    rpk = np.array(relative_peak)
    print(f"L2-norm-of-difference contrast:")
    print(f"  Peak hit (|s_hat - eta| <= grid_step={s_grid[1]-s_grid[0]:.4f}): "
          f"{(pe <= s_grid[1] - s_grid[0] + 1e-9).mean():.3f}")
    print(f"  mean error = {pe.mean():.4f}, max = {pe.max():.4f}")
    print(f"  D(eta)/D(s_hat):  mean = {rpk.mean():.4f}, "
          f"min = {rpk.min():.4f}")

    lpe = np.array(lik_peak_errors)
    lrpk = np.array(lik_relative_peak)
    print()
    print(f"Likelihood-based contrast:")
    print(f"  Peak hit (|s_hat - eta| <= grid_step): "
          f"{(lpe <= s_grid[1] - s_grid[0] + 1e-9).mean():.3f}")
    print(f"  mean error = {lpe.mean():.4f}, max = {lpe.max():.4f}")
    print(f"  D_lik(eta)/D_lik(s_hat):  mean = {lrpk.mean():.4f}, "
          f"min = {lrpk.min():.4f}")


if __name__ == "__main__":
    main()
