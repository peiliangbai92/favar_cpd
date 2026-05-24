# Route 5 (horizon-weighted norm) — numerical evidence

We test whether downweighting the $h = 0$ horizon (where
$\Phi$-only breaks produce zero signal but a spurious "loop"
in the blended path $\bar\Omega_0(\alpha)$) restores
Lemma~A.2's strict-uniqueness of $D(s)$ at $\eta$.

Weights tested: $w_0 \in \{0, 0.001, 0.01, 0.1, 0.5,
\mathrm{uniform}\}$, with $w_h = (1 - w_0)/H$ for $h \ge 1$.

## Sweep at N = 100 (`sweep_w0.py`, 25 reps each)

| mode    | $w_0$    | $c_\star$ min | peak hit | $D(\eta)/D(\hat s)$ min/mean |
|---------|----------|---------------|----------|-------------------------------|
| all     | uniform  | 0.51          | 80%      | 0.96 / 0.99                   |
| all     | 0.000    | 0.27          | 76%      | 0.97 / 1.00                   |
| all     | 0.010    | 0.48          | 80%      | 0.97 / 1.00                   |
| all     | 0.100    | 0.57          | 76%      | 0.97 / 0.99                   |
| all     | 0.500    | 0.37          | 60%      | 0.90 / 0.98                   |
| lambda  | uniform  | 0.05          | 60%      | 0.96 / 0.99                   |
| lambda  | 0.000    | 0.04          | **28%**  | 0.94 / 0.98                   |
| lambda  | 0.010    | 0.04          | 52%      | 0.96 / 0.98                   |
| lambda  | 0.100    | 0.05          | 60%      | 0.97 / 0.99                   |
| phi     | uniform  | **0.13**      | **32%**  | **0.45 / 0.84**               |
| phi     | 0.000    | 0.02          | **56%**  | 0.53 / 0.95                   |
| phi     | 0.010    | 0.21          | 48%      | 0.55 / 0.95                   |
| phi     | 0.100    | 0.16          | 36%      | 0.51 / 0.87                   |
| sigma_v | uniform  | 0.43          | 72%      | 0.68 / 0.94                   |
| sigma_v | 0.000    | 0.19          | 52%      | **0.30 / 0.79**               |
| sigma_v | 0.010    | 0.51          | 64%      | 0.37 / 0.87                   |
| sigma_v | 0.100    | 0.47          | 76%      | 0.68 / 0.94                   |

**Read:** For phi-only break, $w_0 = 0$ improves peak hit from
32% to 56% — a real gain but far from resolving the issue. For
$\sigma_v$-only and $\lambda$-only, $w_0 = 0$ HURTS. No single
value of $w_0$ is optimal across all break modes.

## N-sweep for phi-only (20 reps each, varying seed by N)

| N    | $w_0$   | peak hit | $D(\eta)/D(\hat s)$ min/mean |
|------|---------|----------|-------------------------------|
| 100  | uniform | 60%      | 0.12 / 0.87                   |
| 100  | 0.000   | **85%**  | 0.55 / 0.93                   |
| 100  | 0.010   | 80%      | 0.35 / 0.92                   |
| 200  | uniform | 45%      | 0.27 / 0.86                   |
| 200  | 0.000   | **80%**  | 0.56 / 0.93                   |
| 200  | 0.010   | 75%      | 0.71 / 0.94                   |
| 400  | uniform | 55%      | 0.27 / 0.87                   |
| 400  | 0.000   | 50%      | 0.47 / 0.87                   |
| 400  | 0.010   | 50%      | 0.40 / 0.88                   |

**Read:** $w_0 = 0$ gives a clear improvement at $N = 100, 200$
but the improvement does not persist at $N = 400$. The peak-hit
rate is not monotonically improving with $N$ — suggesting the
issue is genuine population non-uniqueness rather than a finite-N
artifact.

## Diagnosis

The path $\bar\Omega_0(\alpha)$ for $\Phi$-only breaks is a
\emph{loop}: $\bar\Omega_0(0) = \bar\Omega_0(1) = \Lambda \Sigma_v
\Lambda^\top$ but $\bar\Omega_0(\alpha)$ for intermediate $\alpha$
deviates from this constant value because $\bar\Sigma_v(\alpha)$
(the blended OLS-residual covariance) is a non-linear function of
$\alpha$ even when the regime-level $\Sigma_v$ is constant.

Removing the $h = 0$ block (setting $w_0 = 0$) eliminates THIS
loop, but similar (smaller) loops persist at $h \ge 1$ when the
regime parameters interact in non-additive ways. So Route 5
mitigates but does not eliminate the underlying issue.

## Verdict on Route 5

**Helpful but not sufficient.** $w_0 \approx 0.01$ is a reasonable
compromise that improves $\Phi$-only peak hits modestly while
preserving the other modes' performance. But it does not deliver
Lemma~A.2's strict-uniqueness statement.

The fundamental obstacle is that $\bar\Omega(\alpha)$ has
non-additive path structure: the blending operation interacts
$(\Lambda, \Phi, \Sigma_v)$ non-linearly, introducing
intermediate-$\alpha$ excursions that do not align with the chord
direction. No simple horizon weighting eliminates this in
general.

## Suggested next routes

1. **Restate Lemma A.2 as approximate uniqueness.** Instead of
   "$D(s) < D(\eta)$ for $s \neq \eta$", state
   "$D(\eta) \ge (1 - \epsilon) \max_s D(s)$ for a quantitative
   $\epsilon = \epsilon(\bar\rho, \delta_\bullet)$". This is the
   honest statement of what the numerics support.

2. **Direct $D'(\eta) = 0, D''(\eta) > 0$ analysis.** Show that
   $D$ has a local maximum at $\eta$ — this is necessary for
   asymptotic localization, even if other local maxima exist
   globally. The Theorem A consistency proof must then handle
   the global maximization differently (e.g., trimming).

3. **Different contrast.** Use $D(s) = (\text{some other function})$
   instead of the L2-norm-of-difference, e.g., a likelihood-based
   contrast or one that explicitly penalizes the "loop" structure.

Recommend Route 1 (restate as approximate) for the first paper
and leave Routes 2/3 for follow-up work.
