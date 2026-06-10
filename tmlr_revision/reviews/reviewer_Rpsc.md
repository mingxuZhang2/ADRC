# Official Review of Submission11966 by Reviewer Rpsc

**Date:** 09 Mar 2026, 14:55 (modified: 24 Mar 2026, 21:14)

**Visibility:** Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer Rpsc

---

## Summary

This paper addresses common pain points in Lagrangian-based methods for Safe RL, such as parameter sensitivity, control oscillations, and phase lag when handling constraints. To this end, this paper proposes an innovative Active Disturbance Rejection Control-Lagrangian (ADRC-Lagrangian) optimization framework. The core contribution of this method lies in introducing the Extended State Observer (ESO) from control theory to estimate and actively compensate in real-time for the total disturbance composed of model uncertainties and external environmental disturbances. This enables a more robust and faster dynamic response in the regulation of Lagrange multipliers. The paper proves that both traditional Lagrangian methods and PID-Lagrangian methods can be regarded as special cases of this unified framework, and provides a complete stability analysis. Extensive experiments across various complex continuous control tasks (e.g., Safety Gym and Racecar) demonstrate that ADRC-Lagrangian significantly reduces both the frequency and magnitude of safety violations, effectively resolving the instability challenges in CMDP optimization while maintaining high reward performance.

## Strengths And Weaknesses

### Strengths

- The paper is technically robust. The authors provide a rigorous mathematical derivation that frames the Lagrange multiplier update as a control problem, effectively justifying the transition from simple gradient ascent to ADRC.
- The theoretical unification is a highlight — proving that classical Lagrangian and PID-Lagrangian methods are special cases of the ADRC framework adds significant theoretical depth.
- The manuscript offers a coherent progression from the drawbacks of traditional PID techniques to the merits of ADRC.
- The experimental section is robust, utilizing widely accepted benchmarks like Safety Gym and Racecar to ensure the results are accessible and meaningful to researchers in Safe RL.

### Weaknesses

- In Section 4.4 (Equation 18) and the accompanying stability proofs, the paper assumes that the rate of change of the total disturbance is bounded. In Deep RL, policy updates are often non-convex and can be abrupt (exhibiting cliff-like changes). This is particularly true when an agent suddenly enters high-cost regions or undergoes drastic policy shifts due to catastrophic forgetting (or distribution shift). In such scenarios, the derivatives of the cost function may exhibit severe discontinuities. These jump-like disturbances violate the smoothness assumptions inherent to ESO, potentially triggering severe peaking phenomena. Consequently, this could induce unexpected fluctuations in the Lagrange multipliers.
- While the authors claim that ADRC reduces the dependency on parameter tuning, the optimal parameter lower bound introduced in Section 4.4 is actually heavily dependent on the constants. In practical applications, it is nearly impossible to pre-estimate these Lipschitz constants. Furthermore, empirical results in Table 20 show that even within the ADRC framework, the Violation Rate doubles when the parameter shifts from 0.01 to 1. This suggests that despite the theoretical lower bound, the method still necessitates tedious trial-and-error tuning for different environments.

## Scores

| Criterion | Score |
|-----------|-------|
| Soundness | 4: excellent |
| Presentation | 3: good |
| Significance | 3: good |
| Originality | 3: good |

## Key Questions For Authors

1. How were the experimental parameters listed in Table 6 selected? Were they determined through extensive preliminary experiments?
2. It is recommended that the authors include additional comparative experiments against existing SoTA safe RL algorithms. This would more intuitively highlight the contributions of the proposed method.

## Limitations

See weaknesses.

## Overall Recommendation

**4: Weak accept** — Technically solid paper that advances at least one sub-area of AI, with a contribution that others are likely to build on, but with some weaknesses that limit its impact (e.g., limited evaluation). Please use sparingly.

**Confidence:** 3 — You are fairly confident in your assessment. It is possible that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work. Math/other details were not carefully checked.
