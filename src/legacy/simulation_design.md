# Monte Carlo design

Validate the QMLE-FAVAR-CPD theory:
- The likelihood contrast detects breaks in (Λ, Φ, Σv) and joint breaks.
- Λ-only-CPD competitor (Bai-Han-Shi-like) misses Φ and Σv breaks.
- Localization MSE scales as predicted by Theorem B.
- Compensating-shift null (same Ω) is NOT detected — confirms rotation-invariance.

## Cases

For each Case, generate factors from a stable VAR(1) and X via the
FAVAR measurement equation, with a break at $\eta T$:

| Case   | What changes at $\eta$              |
|-------|-------------------------------------|
| **A** | Λ only ($\Phi, \Sigma_v$ unchanged) |
| **B** | $\Phi$ only ($\Lambda, \Sigma_v$ unchanged) |
| **C** | $\Sigma_v$ only ($\Lambda, \Phi$ unchanged) |
| **D** | All three (joint break)              |
| **E** | Compensating shift: $(\Lambda^{(2)}, \Phi^{(2)}, \Sigma_v^{(2)}) = (\Lambda R, R^{-1}\Phi R, R^{-1}\Sigma_v R^{-T})$ — $\Omega$ unchanged, no detectable break |

Parameters:
- $N$ cross-section (varied: 50, 100, 200, 400)
- $T$ length (varied: 200, 400, 800)
- $r$ latent factors = 3
- $K$ observable variables = 1
- $\eta$ = 0.4 (off-center for asymmetric edge cases)
- VAR spectral radius bound $\bar\rho = 0.85$
- Idiosyncratic noise: $\Sigma_e = I_N$

Break magnitude controlled by linear interpolation:
$$R_2^{(\epsilon)} = (1 - \epsilon) R_1 + \epsilon \, R_2^{\text{raw}}$$
with $\epsilon \in \{0.05, 0.1, 0.2, 0.5, 1.0\}$ (vanishing through full).

## Methods

| label  | contrast formula | what it captures |
|--------|------------------|-------------------|
| `qmle` | $-(T_{ab}/2)[\log|\hat\Sigma_v| + N \log \hat\sigma_e^2]$ | full QMLE — ours |
| `lam`  | $-(T_{ab} N / 2) \log \hat\sigma_e^2$                       | measurement-only, Λ-CPD baseline |
| `var`  | $-(T_{ab}/2) \log|\hat\Sigma_v|$                            | transition-only, Φ/Σv-CPD baseline |

All three use the same sub-sample plug-in PCA + VAR estimators;
they differ only in which layer of the log-likelihood is used.

## Metrics

- **Peak hit rate** $\Pr(|\hat\eta - \eta| \leq \tau_{\text{tol}})$
  with $\tau_{\text{tol}} = 2/T$ (within 2 observations).
- **Localization MSE** $\E[(\hat\eta - \eta)^2]$.
- **Size on Case E** (compensating shift): power should not exceed
  the trim-corrected size $\alpha = 5\%$; we report
  $\Pr(D_T(\hat\eta) > \tau_{T})$ for a fixed threshold $\tau_T$.
- **Vanishing-break scaling**: plot $T \cdot \text{MSE}$ vs
  $1/\bmag^2$; should be linear (or sub-linear) under the
  Theorem B rate.

## Plots

1. **Peak hit grid**: heatmap, rows = Case × method, cols = (N, T) pairs.
2. **MSE vs break magnitude** (log-log) for Case D, all three methods.
3. **Case E null behavior**: histogram of $\hat\eta$ — should be uniform
   on the trimmed interval (no concentration at any point).
4. **N scaling**: MSE × T plotted vs N (log-log), should decrease in N.

## Implementation order

1. `src/dgp.py` — RegimeParams + sampling + the 5 Case setups
2. `src/methods.py` — sub-sample QMLE + three contrasts
3. `src/simulation.py` — driver: iterate reps × Cases × (N, T, ε)
4. `src/plot_results.py` — generate the 4 plot types

Output to `outputs/` directory (which is gitignored).
