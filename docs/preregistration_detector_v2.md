# Pre-registration: detector v2 on held-out robots

Written 2026-12-01, before any held-out result of this study exists. Follows `docs/preregistration_detector_anatomy.md`,
whose last section said a new detector variant needs its own pre-registration on its own held-out robots.

## Why

The anatomy study (E1–E4, results in `docs/results_anatomy.md` and `docs/results_anatomy/stochastic.md`) found, on robots
it had already seen:

- E2 / S1: two signals, S* = {A3, Nc} (3-step residual and the cumulative under-estimate), match all 14 (0.848 vs 0.827).
- E3 / T3: in a stochastic world, fitting the trees on the expected-return label L_exp (mean of K = 16 replays) instead of
  the single recorded outcome raises AUROC on L_exp by +0.057 [+0.015, +0.103]; the single-label fit partly learns where
  outcomes are noisy.

Detector v2 combines the two. Nothing is tuned on the held-out robots: S* was fixed by the pre-registered forward
selection, and the label choice by T3.

## Detectors

Both use the published trees (`make_gbt` settings in `src/tools/anatomy_report.py:gbt`), features = each signal and its
running maximum, plus v_hat, r_hat and the step index; fitted on the calibration half (25 episodes), scored on the test
half (25 episodes); step-stratified AUROC.

| Name | Signals | Fit label |
| :-- | :-- | :-- |
| **v1** (published) | the 14 critic signals | single-sample L_ret (recorded episode) |
| **v2** | S* = {A3, Nc} | L_exp (imagined vs mean of K = 16 replays) |
| v1-exp (ablation) | the 14 | L_exp |
| v2-single (ablation) | S* | single-sample L_ret |

Labels and thresholds exactly as in E3 (calibration step 0: positive > P99, negative ≤ P90, in between dropped).

## Held-out robots and data

The 12 grounded robots trained for the live-IR study: PickCube, PokeCube, PullCubeTool, LiftPegUpright × seeds 70, 71, 72
(`new_grounded_<task>_s<seed>`). None was used in E1–E4 or in choosing S* or the label. Each is run with
`src/stochastic.py` at σ ∈ {0, 0.1, 0.2} (executed action = clip(a + σ·N(0, I), −1, 1)): 50 new episodes (seeds 7000+),
K = 16 replays per window from the saved simulator state. 36 runs.

Feasibility smoke (2026-12-01, before this file was committed): 4 episodes, K = 4, σ = 0, one robot per task, only to check
that state save/restore works on these tasks. Its AUROCs are not looked at and the runs are not part of the data.

## Claims (primary label: L_exp, scored on the test half)

Per robot and σ: AUROC(v2) − AUROC(v1). CIs: 2000-sample bootstrap over robots (n = 12).

- **V1 (as good without noise):** σ = 0: mean difference, 95% CI lower bound > −0.02.
- **V2 (better under noise):** σ = 0.1 and 0.2 (per robot, the mean of its two differences): 95% CI lower bound > 0.
- **V3 (survives noise):** mean AUROC(v2) on L_exp at σ = 0.2 ≥ 0.75.

Descriptive (no verdict): the ablations (which of the two changes carries any gain), scores on single-sample labels,
per task, the σ = 0 replay-divergence floor, and the shares of the one-step decomposition as in E3.

Exclusions: a robot × σ where either detector cannot be scored (fewer than 5 positives or negatives) is dropped from that
claim and listed. No other exclusions; no reruns except for cluster failures.

## What is not changed

The published detector and its results stay as they are. v2 is reported as a separate, simpler variant.
