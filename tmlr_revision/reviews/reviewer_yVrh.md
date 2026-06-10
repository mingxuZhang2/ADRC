# Official Review of Submission11966 by Reviewer yVrh

**Date:** 13 Mar 2026, 09:56 (modified: 24 Mar 2026, 21:14)

**Visibility:** Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer yVrh

---

## Summary

This paper proposes a method called Active Disturbance Rejection Control which can reduce oscillations and enhance robustness. And the paper conducts extensive experiments to demonstrate the strengths.

## Strengths And Weaknesses

### Strengths

- This paper proposes a method which can reduce safety violations, constraint violations and average costs.
- The experiments in this article are solid.

### Weaknesses

- The novelty is not entirely clear, and it would be helpful for the authors to further clarify how the proposed method differs from ESO/DOB approaches.
- The theoretical contribution appears limited in novelty, as the derivations mainly rely on the well-established Fourier transform.
- The method introduces additional components such as an observer and reference trajectory shaping, but the computational overhead and potential sensitivity to observer parameters are not thoroughly discussed.

## Scores

| Criterion | Score |
|-----------|-------|
| Soundness | 2: fair |
| Presentation | 2: fair |
| Significance | 3: good |
| Originality | 2: fair |

## Key Questions For Authors

1. How does the proposed method fundamentally differ from existing ESO/DOB-based approaches, and what are its core advantages?
2. What is the exact computational overhead introduced by the observer and trajectory shaping, and how sensitive is the system's performance to variations in observer parameters?

## Limitations

The novelty and distinct differences of the proposed method, compared to existing ESO/DOB approaches, are not clearly articulated.

## Overall Recommendation

**3: Weak reject** — A paper with clear merits, but also some weaknesses, which overall outweigh the merits. Papers in this category require revisions before they can be meaningfully built upon by others. Please use sparingly.

**Confidence:** 4 — You are confident in your assessment, but not absolutely certain. It is unlikely, but not impossible, that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work.
