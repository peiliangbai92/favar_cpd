# Rigor audit of Appendix A.3 (Lemma A.2 proof roadmap)

**Last update: 2026-05-23 — Route (c) likelihood-based contrast adopted.**

Evolution of the proof strategy:
1. **Original (Cholesky IRF, L2 norm)** — Lemma 1 was incorrect; Lemma A.2 needed path-curvature; failed.
2. **Route 4 ($\Omega_h$ tensor, L2 norm)** — Lemma 1 fixed; but Lemma A.2 L2-based proof requires (C5) straightness, which is empirically false.
3. **Route 5 (horizon-weighted L2 norm)** — partial improvement, not robust across all break modes.
4. **Route (c) ($\Omega_h$ tensor, QMLE log-likelihood-ratio contrast)** — **WORKS.** Strict population identification at $\eta$ delivered by Kullback–Leibler positivity (classical CPD theory). Numerical verification: 100% peak hit across all break modes × all N × all eta × all break magnitudes.

This file walks through each step of Appendix~A.3 in `main.tex`
and classifies it as:

- **R** = fully rigorous
- **S** = sketch needs filling in (no conceptual gap, just labor)
- **G** = genuine analytic gap or open question

Where relevant we cite the numerical findings in
`src/findings_lemma_a2.md`.

---

## Lemma 1 ($\Omega$-equivalence orbit, Section 4)

> Two parameter triples produce the same $\Omtens$ iff there
> exists block-diagonal $R = \mathrm{diag}(R_f, I_K)$ with
> $R_f \in GL(\dimF)$ such that
> $\Lambda_2 = \Lambda_1 R$, $\Phi_2 = R^{-1} \Phi_1 R$,
> $\Sigma_{v,2} = R^{-1} \Sigma_{v,1} R^{-\top}$.

**Status: R (was G before Route 4).**

Direct substitution shows that $\Omega_h$ is invariant under this
orbit (the rotations cancel pairwise without invoking any
basis-ordering convention). The previous Cholesky version was
incorrect; this version is correct and the proof in `main.tex`
is now complete.

---

## A.3 Step 1 — derivative of $\bar\Sigma_X$

> $d \bar\Sigma_X / d\alpha = \Delta_X$.

**Status: R.** Direct differentiation of a linear function.

---

## A.3 Step 2 — derivative of $\bar\Lambda$

> Davis–Kahan eigenvector perturbation. Formulas
> \eqref{eq:eigvec-deriv}, \eqref{eq:dLam},
> \eqref{eq:Mblock-in}, \eqref{eq:Mblock-cross}.

**Status: S.** Assumes non-degenerate top eigenvalues, which is
generic. The Frobenius-norm bound $\Fnorm{d\bar\Lambda/d\alpha}
= O(\sqrt{N})$ is correct under condition (C1).

---

## A.3 Step 3 — derivative of $\bar\Phi$

> $d\bar\Phi/d\alpha = \Delta_\Phi M^{-1}$ where
> $\Delta_\Phi = \Delta_{\Gamma_1} - \bar\Phi \Delta_{\Gamma_0}$.

**Status: R.** Direct calculus.

---

## A.3 Step 4a — Schur derivation of $\bar\Sigma_v$

> $\bar\Sigma_v = M - N M^{-1} N^\top$.

**Status: R.** Stationarity within regime + expansion of the
residual covariance.

---

## A.3 Step 4b — derivative of $\bar\Sigma_v$

> Explicit formula \eqref{eq:dSigv}.

**Status: R.** Direct differentiation of the Schur form.

---

## A.3 Step 4c (formerly Cholesky derivative) — REMOVED

Under Route 4 the Cholesky factor no longer enters the IRF tensor.
Step 4c is deleted from the paper.

---

## A.3 Step 5 — chain rule for $d\bar\Omega_h/d\alpha$

> Three-channel decomposition \eqref{eq:dOmega-h-channels} with
> $\bar\Omega_h = \bar\Lambda C_h \bar\Lambda^\top$ and
> $C_h = \bar\Phi^h \bar\Sigma_v \bar\Phi^{h\top}$.

**Status: R.** Direct product rule. The three channels:
- $(I)_h$ = $\dot{\bar\Lambda} C_h \bar\Lambda^\top + \bar\Lambda C_h \dot{\bar\Lambda}^\top$ (loadings)
- $(II)_h$ = $\bar\Lambda [S_h \bar\Sigma_v \bar\Phi^{h\top} + \bar\Phi^h \bar\Sigma_v S_h^\top] \bar\Lambda^\top$ (VAR)
- $(III)_h$ = $\bar\Lambda \bar\Phi^h \dot{\bar\Sigma}_v \bar\Phi^{h\top} \bar\Lambda^\top$ (innovation cov)

Each channel is symmetric by construction. No Cholesky derivative,
no Sylvester equation, no $\mathrm{LTri}_{1/2}$ operator. This is
a substantial simplification over the original draft.

---

## A.3 Step 6 — linear-path comparison

> Path-vs-chord inequality and straightness condition.

**Status: G — substantive open problem (unchanged from before).**

The framework is rigorous; the condition (C5) "straightness
inequality" is empirically false even more strongly for $\Omega$
than for $\Psi$ (`src/findings_lemma_a2.md` Result 2). Mean
straightness ratio $\approx 6$–$8$, far above the required $< 1$.

This is intuitive: $\Omega = \Lambda C \Lambda^\top$ is quadratic
in $\Lambda$, so paths in $\Omega$-space are more curved than
paths in $\Psi$-space.

---

## Proposition A.1

**Status: R (conditional), but (C5) cannot be primitivised.**

The proposition itself is a triangle-inequality + squaring
derivation, perfectly rigorous given its conditions. But
condition (C5) restates the desired conclusion, so the proposition
as currently written is uninformative without a separate proof of
(C5).

---

## Lemma A.2 (population peak)

**Status: empirically partially holds, but FAILS for $\Phi$-only
breaks at moderate magnitudes.**

`src/findings_lemma_a2.md` Result 3 shows:
- For all-break random regimes: 80% of draws have $\hat s$ within
  one s-grid step of η; $D(\eta) / D(\hat s) \ge 0.80$.
- For $\Phi$-only breaks: only 50% within one grid step; $D(\eta) /
  D(\hat s)$ can be as low as 0.32. **In the worst draws, D(s) is
  genuinely maximised away from η.**

This suggests **Lemma A.2 as currently stated is FALSE**, at least
for $\Phi$-only breaks at moderate magnitudes. The lemma needs
either:

(a) An additional assumption excluding pathological $\Phi$-only
    configurations.
(b) A weighting scheme on horizons $h$ that downweights $h = 0$
    (where $\Phi$-only signal is zero) and emphasises $h \ge 1$.
(c) Restatement as "D(s) is within o(1) of D(η)" with a
    quantitative rate, rather than strict uniqueness.

This is the most pressing analytic concern after Route 4 is in
place.

---

## Alternative routes for Lemma A.2 (revised under Route 4)

### Route 1 — direct $D(s)$ analysis

Work directly with $D(s)$ as a function of $s$. The empirical
finding that D(η)/D(ŝ) is close to 1 *on average* but not exactly
1 suggests this route would need to allow for D's near-flatness.

### Route 2 — two-sided path ratio

Show $c_-(\alpha-\beta)^2 \le \|\bar\Omega(\alpha) - \bar\Omega(\beta)\|^2
/ \|\Delta_\Omega\|^2 \le c_+(\alpha-\beta)^2$.
The empirical $c_- \in [0.022, 1.0]$ (with min for $\Lambda$-only
break) is small but non-zero; $c_+$ should be bounded too.
Combined with $s(1-s)(\alpha_1(s) - \alpha_2(s))^2 < \eta(1-\eta)$
this gives D(s) < D(η) iff $c_+/c_- \cdot (\text{ratio}) < 1$.
This may not be guaranteed in all regimes.

### Route 3 — curvature bound (closed via Route 4 partially)

$d^2 \bar\Omega / d\alpha^2$ is now a polynomial of degree 3 in
the regime-difference matrices (quadratic in $\Delta_\Lambda$,
linear in $\Delta_\Phi, \Delta_{\Sigma_v}$). Its norm is bounded
by $\opnorm{\Delta_\bullet}^2 \cdot$ spectral-gap constants. Useful
for vanishing-break regime only.

### Route 5 (NEW) — weighted horizons

Choose $w_h$ in the Hilbert norm to downweight $h = 0$:
$w_0 = 0$, $w_h = \bar\rho^{2h}$ for $h \ge 1$. This makes the
norm depend only on the "dynamic" part of the IRF and might
restore strict uniqueness of D's argmax at η. Requires care that
the contrast still detects pure-$\Sigma_v$ breaks (where the
signal IS in $h = 0$).

---

## Recommended next steps

1. **Diagnose the $\Phi$-only D-peak failure** more carefully:
   plot D(s) for a worst-case draw to confirm where the true
   argmax is. This is the highest-priority next step.

2. **Try Route 5 (weighted horizons)** if the diagnosis confirms
   $h = 0$ is the culprit. Restate Lemma A.2 with horizon-weighted
   norm.

3. **Develop a proof via Route 2** (two-sided ratio) if Route 5
   isn't satisfying.

4. **Revise the rate in Theorem B** to reflect the near-flatness
   of D around η, which translates into a slower localization
   rate than the optimal $O_p(1/(\omega_T^2 (N \wedge T)))$.

---

## Resolved by Route 4

1. ✅ **Lemma 1 corrected**: $\Omega$-orbit is genuinely invariant.
2. ✅ **No Cholesky derivative**: removes $\mathrm{LTri}_{1/2}$
   and Sylvester-equation complications.
3. ✅ **Channel (III) automatically symmetric**: was not the
   case in the Cholesky formulation.
4. ✅ **Basis-alignment artifacts in numerics**: largely removed
   (peak hit rate 80% for all-breaks vs 20% before).

## Resolved by Route (c) — likelihood-based contrast

1. ✅ **Lemma A.2 strict-uniqueness**: now follows from
   Kullback–Leibler positivity between distinct regime distributions,
   the classical CPD identification argument
   ([[bai1997estimating]], [[csorgo1997limit]]).
2. ✅ **No path-curvature analysis needed**: the QMLE contrast
   $D(s) = s \ell^\star(\alpha_1) + (1-s) \ell^\star(\alpha_2) - \ell^\star(\eta)$
   has a unique maximum at $\eta$ for any distinct regimes,
   regardless of how curved the parameter path is.
3. ✅ **Numerical verification**: across N ∈ {50,100,200,400},
   break magnitudes ε ∈ {0.05, …, 1.0}, all 4 break modes, all η
   values tested, peak hit = 100% and D(η)/D(ŝ) = 1.000 every time.

## Why the L2 contrast failed and the likelihood didn't

The L2 contrast $D_{L^2}(s) = s(1-s)\|\bar\Omega(\alpha_1) -
\bar\Omega(\alpha_2)\|^2$ measures Euclidean-like distance in a
$\mathcal{H}_T$-tensor space and inherits all the path-curvature
pathology of the blended map $\alpha \mapsto \bar\Omega(\alpha)$.

The likelihood contrast $D(s)$ is intrinsic to the
\emph{distribution} of $X$ on each sub-sample. The relevant
"distance" between regime distributions is the KL divergence,
which is strictly positive for any two distinct regimes and has
no path-loop pathology.

## Implications for the paper (now executed)

- Section 2: detection statistic switched to QMLE log-likelihood
  ratio. $\Omega$ still characterises the null but no longer
  defines the statistic.
- Section 4 (Estimator): Stage 3 is now the QMLE-based contrast.
- Lemma A.2 proof: KL-positivity argument, citing Bai (1997) and
  Csörgő–Horváth (1997).
- Appendix A.3 (spectral perturbation): repurposed for the rate
  in Theorem B, no longer needed for Lemma A.2.

## Remaining theoretical tasks

1. Verify the localization rate $O_p(1/(\bmag^2 (N \wedge T)))$
   under the likelihood contrast (likely standard Bai 1997 rate
   plus PCA estimation rates from Bai 2003).
2. Establish the relationship $\bmag^2 \asymp \mathrm{KL}$ between
   the IRF-tensor norm and KL divergence for "nearby" regimes.
3. Complete the chain-rule machinery in Appendix A.3 to extract
   $D''(\eta)$ explicitly.
