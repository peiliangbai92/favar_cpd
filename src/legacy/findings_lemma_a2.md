# Numerical findings on Lemma A.2 (path-length lower bound)

This file records what `verify_lemma_a2.py` shows about
Proposition A.1's straightness-based sufficient condition and
the underlying Lemma A.2.

Two formulations were tested:

- **Original (Cholesky IRF):**
  $\Psi_h = \Lambda \Phi^h \mathrm{chol}(\Sigma_v)$ — basis-dependent.
- **Route 4 (response-covariance):**
  $\Omega_h = \Lambda \Phi^h \Sigma_v (\Phi^h)^\top \Lambda^\top$ — rotation-invariant.

## Result 1 — Path-length lower bound HOLDS in both formulations

Both tensors satisfy
$\min_{\alpha \neq \beta}
  \|\bar T(\alpha) - \bar T(\beta)\|_{\mathcal{H}}^2
  / \bigl((\alpha-\beta)^2 \|\Delta_T\|_{\mathcal{H}}^2\bigr) > 0$
robustly:

| break mode      | $c_\star$ min (Cholesky) | $c_\star$ min ($\Omega$) |
|-----------------|--------------------------|---------------------------|
| all (random)    | 0.59                     | 0.52                      |
| $\Lambda$-only  | 0.014                    | 0.023                     |
| $\Phi$-only     | 0.56                     | 0.22                      |
| $\Sigma_v$-only | 0.21                     | 0.43                      |

The lemma's conclusion is empirically robust under either
formulation.

## Result 2 — Straightness condition (C5) is FALSE in both formulations

$\sup_\gamma \|d\bar T/d\alpha\big|_{\alpha=\gamma} - \Delta_T\|
 / \|\Delta_T\|$, supposed to be $< 1$:

| break mode      | (Cholesky) | ($\Omega$) |
|-----------------|------------|-------------|
| all             | 3.86–5.70  | 6.43        |
| $\Lambda$-only  | 4.01       | 7.62        |
| $\Phi$-only     | 1.77       | 8.20        |
| $\Sigma_v$-only | 1.88       | 6.47        |

The $\Omega$ path is actually *more curved* than the Cholesky
path, which is intuitive: $\Omega = \Lambda C \Lambda^\top$ is
quadratic in $\Lambda$ where the Cholesky IRF was linear.

**Conclusion**: Proposition~A.1 cannot be discharged through (C5)
under either formulation. The proof of Lemma~A.2 must take a
different route — see "Alternative routes" below.

## Result 3 — Population peak D(s) at η

D(s) reports the contrast at candidate change-point fraction s.
The argmax should equal the true η.

In Cholesky-IRF this was contaminated by basis-alignment artifacts.
Route 4's $\Omega$ tensor removes these:

| break mode (rand spans)  | hit rate (Cholesky) | hit rate ($\Omega$) |
|--------------------------|---------------------|----------------------|
| all                      | 20%                 | 80%                  |
| $\Lambda$-only           | 20%                 | 60%                  |
| $\Phi$-only              | 95%*                | 50%                  |
| $\Sigma_v$-only          | 100%*               | 83%                  |

*The Cholesky $\Phi$-only and $\Sigma_v$-only hit rates were high
because under those break types the loadings are constant and
the basis-alignment problem vanishes.

**The $\Omega$ formulation is uniformly better** for the all-break
case (most realistic in applications), going from 20% to 80% peak
hits.

### But: D(η) is close to but not exactly the maximum

Diagnostic: $D(\eta) / D(\hat s) \in [0.32, 1.0]$:

| break mode      | mean ratio | min ratio |
|-----------------|------------|-----------|
| all             | 0.984      | 0.80      |
| $\Lambda$-only  | 0.987      | 0.95      |
| $\Phi$-only     | 0.873      | 0.32      |
| $\Sigma_v$-only | 0.959      | 0.62      |

So D(s) is mostly flat near its maximum, and the "argmax" can
shift to nearby s values by small numerical/discretization
effects. **In the $\Phi$-only mode** the shift can be substantial
(min ratio 0.32 — i.e., D(η) is only one-third of D(ŝ) in the
worst case).

This means **Lemma A.2's strict-uniqueness statement
("D(s) < D(η) for s ≠ η") may FAIL for $\Phi$-only breaks** —
the population maximizer of D(s) can land off η.

### Possible explanations and next steps

(a) The lemma might be true asymptotically but the *finite*
N, T regime exhibits a flat plateau. This is consistent with
Theorem A consistency (which is asymptotic).

(b) The lemma might require an additional assumption excluding
$\Phi$-only breaks where the loading-direction signal is absent
at $h = 0$. (Recall $\Omega_0 = \Lambda \Sigma_v \Lambda^\top$ is
constant under $\Phi$-only breaks.)

(c) The proof strategy should be re-cast around "D(s) is uniformly
near its max at η" with a quantitative rate, not strict uniqueness.

(d) An additional weighting $w_h$ in the Hilbert norm could be
tuned to give the $h = 0$ block less weight (where the
$\Phi$-only signal is zero), shifting the population maximum
back to η.

## Open analytic tasks (for the paper)

1. **Strengthen Lemma A.2** to handle $\Phi$-only and similar
   modes where $\Omega_0$ is constant across regimes. Options:
   add an assumption on the "signal at $h \ge 1$", or change the
   norm to weight horizons unequally.

2. **Find a proof route that does not rely on (C5)** — Routes 1
   (direct D'(s) analysis), 2 (two-sided ratio), 3 (curvature
   bound). Routes 1 and 2 look most promising given the
   empirical c_star bounded away from 0.

3. **Quantify the "near-flatness" of D(s) around η** explicitly
   to derive vanishing-break localization rate.
