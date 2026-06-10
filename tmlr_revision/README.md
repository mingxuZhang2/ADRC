# TMLR Revision Diff Package

Materials for checking the TMLR revision of *"Enhance the Safety in Reinforcement Learning by ADRC Lagrangian Methods"*.

## Contents

| File | Description |
|------|-------------|
| `tmlr_2025_submitted.tex` | The originally submitted TMLR version (46 pages, commit `f635294`) |
| `tmlr_2025_revised.tex` | The current revised version (51 pages) |
| `tmlr_2025_revision.diff` | Unified git diff of the manuscript (`tmlr_2025.tex`) and bibliography (`example_paper.bib`) between the two versions |
| `TMLR_revision_checklist.md` | The 29-item revision checklist derived from the three TMLR reviewer reports (2prG, xLb3, 6wMW), all items addressed; each diff hunk maps to a checklist item |
| `reviews/reviewer_8Wf8.md` | Full text of conference reviewer 8Wf8 (weak reject: Theorem 4.2 scope, notation gaps, benchmark breadth) |
| `reviews/reviewer_Rpsc.md` | Full text of conference reviewer Rpsc (weak accept: disturbance smoothness assumption, parameter-bound practicality) |
| `reviews/reviewer_yVrh.md` | Full text of conference reviewer yVrh (weak reject: ESO/DOB novelty, computational overhead) |

Note: the `reviews/` folder contains the verbatim reviews from a separate conference submission of this work (Submission11966); they overlap heavily with the TMLR concerns and are included as additional checking context. The TMLR reviews themselves (reviewers 2prG, xLb3, 6wMW) are preserved item-by-item in `TMLR_revision_checklist.md`, which quotes each concern alongside its resolution.

## Summary of major changes

1. **C1/C2 (Appendix C.2 proof repair)**: unified sign convention `e_f := f_hat − f`, full derivation of error dynamics and `f_hat_dot = −ω_o e_f`, and a rewritten phase-lag analysis via estimation channels `H(s) = ω_o/(s+ω_o)` and `H_I(s) = k_i/((s+ω_o)(s²+k_ad s+k_ap))`. The phase-ordering result is now unconditional; the redundant condition on `ω_o` was removed from Theorem 4.2.
2. **C4**: explicit proof that PID Lagrangian is a special case, with stated conditions.
3. **C5**: Eq. (11) explicitly framed as a modeling abstraction with a "Status of this formulation" discussion.
4. **R1**: headline numbers replaced by Table-1-anchored statistics (TD3-ADRC vs TD3-Lag on CarPush: violation rate 80.94%→40.62%, magnitude 20.68→2.85, average cost 43.43→20.65).
5. **R2**: nonnegativity projection added to the ADRC update law.
6. **R6/R7/R8, S1–S5**: ± defined as std over seeds, appendix TOC and descriptive titles, disturbance-class assumptions discussed, universality claims softened, magnitude-ratio inequality proven, limitations paragraph added.
7. **Notation fixes** flagged in review: explicit `(K_i, K_p, K_d) = (α, β, γ)` mapping after Eq. (10); discrete-time realization of `x₁, x₂` stated after Eq. (11).

## How to check

Read `tmlr_2025_revision.diff` against `TMLR_revision_checklist.md`: every insertion or modification should trace back to a checklist item (or to typo/consistency fixes). The two full `.tex` files are provided so any hunk can be read in full context.
