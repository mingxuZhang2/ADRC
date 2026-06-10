# Official Review of Submission11966 by Reviewer 8Wf8

**Date:** 13 Mar 2026, 01:50 (modified: 24 Mar 2026, 21:14)

**Visibility:** Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer 8Wf8

---

## Summary

The paper applies ADRC to the Lagrange multiplier update in safe RL, framing the dual update as a closed-loop control problem to reduce oscillation and phase lag. The idea is well-motivated and Proposition 4.1 cleanly generalizes PID/classical Lagrangian as special cases, but the paper fails on three fronts: the core theoretical guarantee (Theorem 4.2) applies only to a linearized proxy ODE, not the actual RL training loop; the notation is broken throughout with undefined variables, a missing derivation step between Eq. 16 and 17, and irreproducible formulas; and the empirical evaluation uses only two pre-2021 baselines, cherry-picks headline statistics from the best-case on-policy setting while off-policy results show near-parity with PID, and has unexplained numerical inconsistencies between tables.

## Strengths And Weaknesses

### Strengths

- Oscillation and phase lag in Lagrangian multiplier updates are genuine pain points in safe RL training, and the framing of the dual update as a closed-loop control problem is a natural and productive analogy. The motivation to replace fragile PID tuning with a more principled adaptive scheme is clearly articulated.
- Proposition 4.1 formally establishes that classical Lagrangian and PID Lagrangian methods are special cases of the ADRC update (Eq. 17). This provides a clean theoretical justification for the claim that ADRC strictly generalizes prior methods, and the algebraic mapping between (Kp, Kd, Ki) and (kap, kad, omega_o) is explicit.
- Applying ADRC as a drop-in replacement for the dual update across four backbone algorithms (PPO, TRPO, DDPG, TD3) and reporting consistent improvements in violation rate, violation magnitude, and average cost is a strength.

### Weaknesses

**W1. Theorem 4.2 limitations:**
- The frequency-domain analysis is performed on the linearized, time-invariant surrogate dynamics of Eq. 11. But the actual safe RL system is highly nonlinear and non-stationary: the policy changes at every update step, and the 'disturbance' f(x1, x2, t) changes accordingly. The theorem is a property of a fixed linear system, not of the actual training loop.
- The condition omega_o > max{(kap - omega^2 * kad), omega*_o} required for the phase-lag result is stated in the theorem but never verified empirically. The experiments do not report whether the adaptively chosen omega_o (from Eq. 21) actually satisfies this condition during training. The guarantee may be vacuously satisfied or violated in practice.

**W2. Notation problems:**
- In Eq. 9, the PID update uses alpha for the I-gain, beta for the P-gain, and gamma for the D-gain. In Eq. 10, the same terms are relabeled Ki, Kp, Kd without explanation. The mapping is never stated formally: what is the relationship between (alpha, beta, gamma) and (Kp, Ki, Kd)?
- In Eq. 11, the closed-loop system uses x1 = Jc (cumulative cost) and x2 = x1_dot (its derivative). But in the ESO definition (Eq. 15), the input to the observer is written as x2, and in Eq. 16, both x1 and x2 appear as state variables in the control law. The paper never explicitly defines what x2 is in the discrete RL setting, where 'derivative' is ambiguous.
- Eq. 16 defines the control input u(t) = kap*(x1 - r) + kad*(x2 - r_dot) + f_hat - r_ddot. But after substituting the ESO (Eq. 15) to obtain Eq. 17, the term -r_ddot disappears without explanation. The derivation from Eq. 16 to Eq. 17 is never shown and appears to silently drop a term.
- The variable w0 appears in the ablation study (Table 4, 'Delete w0') but is never defined in the main text. Readers cannot understand what is being ablated.

**W3. Benchmark Evaluation Is Weak:**
- Only two baselines. The entire comparison rests on classical Lagrangian and PID Lagrangian methods, both from before 2021.
- Limited environment variety. Main results (Table 1, Figure 1) cover only 4 tasks: CarPush, RacecarGoal, CarCircle, CarButton. These are all from the same OmniSafe benchmark with similar physics. No evaluation on more diverse or challenging environments such as: Safety-Gymnasium locomotion tasks (AntSafe, HalfCheetahSafe), Bullet-Safety-Gym tasks, or tasks with discrete action spaces.
- Final performance vs. training performance conflated. Tables 1 and 2 report metrics averaged over the entire training run, not at convergence. The paper does include a final-performance analysis (Table 5, Sec. 5.6), but only for the Swimmer and Hopper environments, and only comparing ADRC vs. PID -- not against the full baseline set.

**W4.** The model assumes x1_ddot = f(x1, x2, t) + u(t), treating the policy update as an additive perturbation u(t) = lambda_t. But in practice, the Lagrange multiplier does not directly control the cost derivative -- it influences the policy gradient, which in turn changes the cost through complex nonlinear dynamics. The additive control model is a strong simplification that is never empirically validated.

**W5. Missing comparisons with related work:**
- Adaptive primal-dual methods (Chen et al., 2024, cited) also aim to adaptively tune the Lagrange multiplier update rule. The paper does not compare against this method theoretically or empirically, despite the clear overlap.
- APPO (Dai et al., 2023, cited) specifically targets oscillatory behavior in safe RL training. The paper claims to address the same problem but does not include APPO as a baseline in the main experiments.
- The Zhong et al. (2020a) paper that establishes the PID-ADRC parameter connection is cited extensively for the ESO design and the lower-bound derivation, but the paper does not clearly state what additional theoretical work is done beyond applying results from Zhong et al. to the safe RL setting.

## Scores

| Criterion | Score |
|-----------|-------|
| Soundness | 2: fair |
| Presentation | 3: good |
| Significance | 2: fair |
| Originality | 2: fair |

## Key Questions For Authors

1. **On Eq. 16 to Eq. 17:** The derivation from Eq. 16 (u(t) = kap*(x1-r) + kad*(x2-r_dot) + f_hat - r_ddot) to Eq. 17 is not shown. The -r_ddot term appears in Eq. 16 but not in Eq. 17. Where does this term go? Can the authors provide the step-by-step substitution of the ESO (Eq. 15) into Eq. 16 to obtain Eq. 17?
2. **In Eq. 9 vs Eq. 10:** Eq. 9 uses (alpha, beta, gamma) for the PID gains and Eq. 10 uses (Kp, Ki, Kd). What is the explicit mapping between these two sets of coefficients? Are they identical, or related by a transformation?
3. **'w0'** appears in the ablation study (Table 4) but is never defined in the main text. What does w0 represent? Is it the same as omega_o (the ESO gain)?
4. For DDPG and TD3 on RacecarGoal, ADRC provides only marginal improvement over PID Lagrangian (within one standard deviation). Can the authors explain why ADRC is less effective in the off-policy setting? Does the ODE surrogate model break down when replay buffers are used?

## Limitations

I am not aware of any potential negative societal impact of the paper.

## Overall Recommendation

**3: Weak reject** — A paper with clear merits, but also some weaknesses, which overall outweigh the merits. Papers in this category require revisions before they can be meaningfully built upon by others. Please use sparingly.

**Confidence:** 4 — You are confident in your assessment, but not absolutely certain. It is unlikely, but not impossible, that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work.
