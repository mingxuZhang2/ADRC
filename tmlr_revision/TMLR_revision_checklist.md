# TMLR Revision Checklist

Paper: "Enhance the Safety in Reinforcement Learning by ADRC Lagrangian Methods"

Reviewers: **2prG**, **xLb3**, **6wMW**

---

## Critical Issues (Must Fix)

### C1. Sign Convention and Math Consistency
- **Raised by**: 6wMW (primary), xLb3
- [x] **C1.1** Unified to negative feedback: Eq.(11) now reads `ẋ₂ = f - λ_t` with explanatory text. Matches appendix surrogate channel.
- [x] **C1.2** ESO Eq.(15) changed from `-ω_o u` to `+ω_o λ`. Appendix B derivation updated: substitute step uses `+ω_o(·)`, all `u` replaced with `λ`. Now consistent with appendix Eq.(eso-appendix).
- [x] **C1.3** Eq.(6) now correctly states gradient descent: `λ̇ = -α ∂L/∂λ = α g(π)`, with explicit note that `∂L/∂λ = -g(π)`.

### C2. Algorithm 1 vs. Equation Mismatch
- **Raised by**: 6wMW, xLb3
- [x] **C2.1** Fixed K_D coefficient in Algorithm 1: `K_D = omega_o + k_{ap}` → `K_D = omega_o + k_{ad}`.
- [x] **C2.2** Verified: all Algorithm 1 coefficients (K_P, K_I, K_D, -r̈) match Eq.(17) after sign fix.
- [x] **C2.3** (found during revision) Algorithm 1 had an unclosed `\Repeat` block (no `\Until`) since the original submission — latent algorithmicx error. Added `\Until{training terminates}`.

### C3. Baseline Tuning Details
- **Raised by**: 2prG (critical), 6wMW
- [x] **C3.1** Added "Hyperparameter Protocol" paragraph in Section 5.1 stating all methods use OmniSafe defaults with no method-specific tuning.
- [x] **C3.2** Explicitly stated ADRC reuses PID's default gains; no extra search budget for any method.
- [x] **C3.3** Pointed to existing sensitivity experiments (Sec 5.3 + Appendix PID sensitivity) as evidence. Expanded Appendix E.1 with full fair-comparison protocol description.

### C4. Proof of Proposition 4 Missing/Unfindable
- **Raised by**: 2prG
- [x] **C4.1** Proposition now has explicit conditions: constant omega_o + r(t)=d.
- [x] **C4.2** Added inline proof with explicit mapping: K_p = k_ap + omega_o k_ad, K_i = omega_o k_ap, K_d = k_ad + omega_o. The initially added classical-limit claim (k_ap, k_ad → 0) was later found to be incorrect: the reachable PID gains satisfy K_p·K_d ≥ K_i identically, so pure integral control is not attainable even in the limit. Replaced by Remark rem:reachable_gains, which proves the exact characterization (reachable iff K_p·K_d ≥ K_i) and positions the classical update as the degenerate member of the PID family; abstract, introduction, contribution 1, and conclusion wording adjusted to claim only the characterized subfamily.
- [x] **C4.3** Added paragraph clarifying that the equivalence does NOT hold during actual ADRC training (omega_o is adaptive, r(t) ≠ d), which is precisely the source of ADRC's advantage.

### C5. Status of Closed-loop Formulation Eq.(11)
- **Raised by**: xLb3 (critical for recommendation)
- [x] **C5.1** Added "Status of this formulation" paragraph after Eq.(11): explicitly states it is a modeling abstraction / control-theoretic lens, NOT a rigorous derivation. Notes f is *defined* as the residual closing the equation; the substantive assumption is the disturbance class Eq.(18), not Eq.(11) itself.
- [x] **C5.2** Gap discussed in the same paragraph using reviewer's framing: lambda reweights primal objective → discrete SGD policy update → new trajectory distribution → cost change. Eq.(11) compresses this indirect/discrete/stochastic chain into one additive channel; the mismatch is absorbed into f and estimated by the ESO (ADRC's design premise). Theory scoped: Prop 4.1 is algebraic (independent of Eq.11), Thm 4.2 characterizes surrogate dynamics, predictions validated empirically in Sec. 5.

### C6. L3 Determination Not Explained
- **Raised by**: xLb3
- [x] **C6.1** Clarified that L3 does NOT enter omega_o* computation (per Zhong et al. Remark 1). L3 only affects residual error constants eta_1, eta_2. Revised Sec 4.4 and Appendix C.1 to separate these roles. Added full polynomial coefficients n_i (also addresses 6wMW's reproducibility concern).

---

## Required but Non-Critical Issues

### R1. Improvement Claims vs. Table Numbers
- **Raised by**: xLb3, 2prG
- [x] **R1.1** Verified by scanning all 30 tables: the old 74/89/67 numbers did NOT correspond to metric-consistent entries anywhere (all near-matches were Magnitude-column reductions mislabeled as rate/cost). Replaced with claims anchored to a single Table 1 comparison (TD3-ADRC vs TD3-Lag on CarPush): violation rate -49.8% (80.94→40.62), magnitude -86% (20.68→2.85), avg cost -52% (43.43→20.65). Updated abstract + intro (with explicit numbers and Table 1 ref) + added anchoring sentence in Sec 5.2. Also noted complete elimination of violations on Ant tasks (CPPO AntCircle 13.98→0.00, TD3 AntButton 3.31→0.00) per Appendix F.2.

### R2. Non-negativity of Multiplier
- **Raised by**: xLb3
- [x] **R2.1** ADRC law Eq.(17) now wrapped in `(...)_+` exactly mirroring PID Eq.(9), with explanatory sentence: `(·)_+ = max(0,·)` projects onto nonnegative orthant; Algorithm 1 implements it; Appendix "Projection and saturation" (now labeled appendix:projection) verifies projection is non-expansive so the tracking analysis is unaffected; frequency-domain analysis stated to use the unprojected law for readability. Prop 4.1 inline proof expression also wrapped in `(...)_+` for full consistency.

### R3. Missing Citations
- **Raised by**: 2prG
- [x] **R3.1** Added MRAC citations at the uncited Introduction mention (the Related Work mention was already cited): \citep{nguyen2018model, mrac_PID}.
- [x] **R3.2** Added Lyapunov-based adaptive scheme citation: \citep{parks1966liapunov} (Parks 1966, "Liapunov redesign of model reference adaptive control systems" — the canonical reference). All keys already in the bib, no bibtex changes needed.

### R4. omega_o Notation Not Introduced Before Eq.(10)
- **Raised by**: 2prG (typo)
- [x] **R4.1** Resolved (largely by the C1 rewrite): omega_o now first appears in ESO Eq.(15) and is defined immediately after as "the observer gain, controlling how aggressively the estimate adapts" (wording upgraded to the standard term "observer gain"). No earlier uses remain outside comments.

### R5. Typo: "Use the OmniSafe to do the experiments"
- **Raised by**: 2prG
- [x] **R5.1** Fixed: "We use OmniSafe for our experiments".

### R6. +/- in Tables: std vs. SEM
- **Raised by**: xLb3
- [x] **R6.1** Confirmed by Dr. Zhang: +/- is standard deviation. Added global statement in Sec 5.1 ("mean ± one standard deviation over independent random seeds; five seeds for main benchmark, three for velocity tasks") and added the note to Table 1 caption.

### R7. Appendix Organization
- **Raised by**: 2prG ("I would also like to see a better organization of the appendix"; root complaint — couldn't find Prop 4 proof — already fixed by C4)
- [x] **R7.1** Added appendix-only table of contents (titletoc \startcontents/\printcontents, depth=subsection) on its own page after \appendix. Renamed vague titles: A "Process of Solving ODE" → "Derivation of the Transient Reference Trajectory r(t)"; B "Simplify the ESO" → "From the ESO to the ADRC Update Law"; C "Theoretical Details" → "Proofs and Theoretical Analysis". Each of A/B/C now opens with one sentence stating which main-text equation/theorem it supports. C's intro explicitly notes Prop 4.1's proof is inline in the main text. Added \label{appendix:proof_thm3} to C.2 and retargeted the post-Theorem-4.2 pointer from C.1 to C.2. No sections physically moved (keeps all \refs and rebuttal citations like "Appendix F.4, Tables 16-19" valid).

### R8. Discussion of Eq.(18) Assumptions
- **Raised by**: 2prG
- [x] **R8.1** Added "How restrictive is this disturbance class in practice?" paragraph in Sec 4.4 right after the Eq.(18) explanation. Three-point argument: (1) bounded episodic costs + trust-region/clipped updates structurally limit drift of cost derivatives; (2) constants never needed globally/a priori — L1, L2 estimated online via finite differences (Eq. calculate_L1_L2), L3 not needed for gain selection; (3) honest limitation: bounded variation of w(t) is most at risk under abrupt policy shifts (off-policy replay) — mitigated by transient r(t), and empirically graceful degradation shown via noise-injection experiments (Appendix F.6) and off-policy results (Table 1). Connects to C5's framing (the substantive assumption is Eq.(18), not Eq.(11)).

---

## Suggested Improvements (Non-Required, Would Strengthen)

### S1. Delayed-Cost / Time-Delay Discussion
- **Raised by**: xLb3
- [x] **S1.1** Added "Limitations and future work" paragraph in Conclusion with the two-regime analysis: (1) within-episode delays are absorbed by episodic aggregation J_c — no delay enters the multiplier loop (credit assignment is an orthogonal issue shared by all methods); (2) cross-iteration dead time (async evaluation, replay mixing stale policies) is a genuine limitation — classical ADRC needs delay compensation \citep{zhao2014adrc_delay} and our omega_o* analysis does not model dead time; (3) empirical tie-in: off-policy DDPG/TD3 results act as a mild-delay stress test, gains erode but persist; future work: delay-compensated ESO. (Both of xLb3's options done: softening was S2, limitation paragraph is this.)

### S2. Soften Universal Applicability Claim
- **Raised by**: xLb3, 6wMW
- [x] **S2.1** Both occurrences softened and made specific (abstract had no universality claim; only research question Q3 and Sec 5.2 opener did). Q3: "applied universally to any" → "transfer across different Lagrangian-based safe RL algorithms, covering both on-policy and off-policy methods". Sec 5.2: "universal applicability to any" → "broad applicability — it modifies only the multiplier update rule and is agnostic to the underlying policy optimizer — across four backbone algorithms, on-policy (TRPO, CPPO) and off-policy (DDPG, TD3)". Claims now factual and falsifiable rather than universal.

### S3. Safe Policy Improvement References
- **Raised by**: xLb3
- [x] **S3.1** Added sentence at the end of Related Work "Safe RL" paragraph citing SPIBB (laroche2019spibb, ICML 2019) and the reviewer's suggested reference (scholl2022spi, arXiv:2208.00724) as complementary offline approaches not requiring a CMDP formulation. New bib entries added.

### S4. Tail-Risk Metrics
- **Raised by**: xLb3
- [x] **S4.1** Added to the same "Limitations and future work" paragraph: metrics are expectation-based; tail-sensitive criteria such as CVaR of episodic cost (mean cost of worst 1% of episodes) would clarify robustness to rare severe unsafe episodes; left to future work — exactly the future-work mention xLb3 requested.

### S5. Inequality Justification — TREAT AS REQUIRED
- **Raised by**: 6wMW (listed as a formal Weakness; 6wMW answered "No" to claims-supported)
- [x] **S5.1** Fixed with explicit conditions + full proof. Key insight: the paper's own derivation implicitly used the matched parameterization (k_p, k_i, k_d) = (k_ap + ω_o·k_ad, ω_o·k_ap, k_ad + ω_o) — the Prop 4.1 equivalent gains (this is what makes the denominator factor as (s+ω_o)(s²+k_ad·s+k_ap)). Changes: (1) Theorem 4.2 statement now requires k_ap, k_ad > 0 and states the matched baseline; (2) main-text setup sentence explains ADRC is compared against the controller it reduces to when frozen; (3) appendix proof states the matched gains explicitly (eq:matched_gains) and replaces the bare "<1" with the computed gap: D − N = ω_o²ω² + ω_o·k_ad·(2k_ap + ω_o·k_ad) > 0 for all ω ≥ 0 (cross terms cancel exactly; verified numerically over 100k random parameter draws); (4) added Remark acknowledging the inequality need not hold for arbitrary untied PID gains (degenerates to equality at k_p=k_ap, k_d=k_ad) — directly conceding 6wMW's observation and showing the fix.

---

## Summary by Reviewer

| Reviewer | Recommendation | Key Concerns |
|----------|---------------|--------------|
| **2prG** | Needs changes | Baseline tuning details, Proposition 4 proof, missing citations, appendix organization |
| **xLb3** | Mostly positive | Eq.(11) status, sign error in Eq.(6), L3 determination, improvement claims, non-negativity |
| **6wMW** | Needs changes | Sign conventions throughout, Algorithm 1 mismatch, special-case proof incomplete, baseline tuning |

## Priority Order for Revision

1. **C1 + C2**: Fix all sign conventions and Algorithm 1 mismatch (affects trust in all theoretical results)
2. **C5**: Clarify Eq.(11) status (critical for xLb3's recommendation)
3. ~~**C3**: Add baseline tuning details~~ DONE
4. ~~**C4**: Provide complete proof of PID/Classical as special cases~~ DONE
5. ~~**C6**: Explain L3 determination~~ DONE
6. **R1**: Fix improvement claims to match tables
7. **R2-R8**: Address remaining required changes
8. **S1-S5**: Add suggested improvements
