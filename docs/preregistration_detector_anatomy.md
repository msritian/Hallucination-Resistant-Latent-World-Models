# Pre-registration: anatomy of the learned Bellman audit (E1–E4)

Written 2026-11-23, before any result of these experiments was produced. Motivation: the 2026-11-16 meeting asked four
questions about the detector (Part 1), not the gating work:

1. In a stochastic world, can critic error (and aleatoric noise) dominate the residual instead of being negligible next to
   model error?
2. Which of the 14 signals actually carry the detection? Start one by one with A and Ac, and look at over-estimates and
   under-estimates separately.
3. Pseudo-reward critics as an ensemble (reading A, confirmed by the user 2026-11-23): a Horde of critics, each for a
   named pseudo-reward (cumulant), as extra features for the trees.
4. Ac (the running signed sum) can cancel over- and under-estimates. Derive bounds.

Theory for 1 and 4: `docs/theory_signal_anatomy.md` (written alongside the code; the claims below do not depend on it).

## Robots and split

The 15 ManiSkill3 robot pairs of the main detector results (grounded + stock twin, H = 12 windows along the real
actions, the robot's 50 saved simulator-labelled episodes: 25 calibration / 25 test, unchanged).

- **Development** (all selection choices are made here): s10 Push, Stack, YCB, Peg; s20 Stack, YCB; s30 Stack, YCB (8).
- **Exam** (claims): s40 Push, Stack, YCB; s50 Push, Stack, YCB, Peg (7).
- Primary model: grounded. The stock twins are a replication set (reported, no verdict).

Detector, trees and AUROC are unchanged from the main results: `make_gbt` (HistGradientBoosting, 200 iterations,
15 leaves), features = each signal plus its running maximum, plus v_hat, r_hat and the step index; fitted on the
calibration half, scored on the test half; step-stratified AUROC. CIs: 2000-sample bootstrap over robots (exam, n = 7).

## Labels

All thresholds come from the calibration half, step 0 (as in the main results): positive > P99, negative ≤ P90, in between dropped.

| Name | Definition at step t (t = 0..10) | Role |
| :-- | :-- | :-- |
| L_ret (main) | \|Σ_{j≤t} γ^j (r̂_{j+1} − r_{j+1})\| | as all previous results |
| L_step | \|r̂_{t+1} − r_{t+1}\| | per-step error; does not cancel |
| L_lat | ‖ẑ_{t+1} − z_{t+1}‖ (encoded real state) | errors the reward does not show |
| L_ret+ / L_ret− | L_ret positives whose signed sum is > 0 (optimistic) / < 0 (pessimistic), each against all L_ret negatives | sign split |

## New signals (from the signed residual Δ_k = r̂_k + γV(ẑ_{k+1}) − Q(ẑ_k, a_k))

A⁺ = max(Δ, 0) (= Ao), A⁻ = max(−Δ, 0); cumulative over-estimate P_t = Σ_{k≤t} γ^k A⁺_k, under-estimate N_t = Σ γ^k A⁻_k,
total variation T_t = P_t + N_t, and consistency ρ_t = Ac_t / T_t ∈ [0, 1] (Ac_t = |P_t − N_t|). "Sign set" = {A⁻, P, N, T, ρ}.

## E1 — signal anatomy (descriptive, no verdicts)

Per robot, then mean and range: (a) AUROC of every raw signal alone (14 + sign set) for each label type and for L_ret+ /
L_ret−; (b) critic part vs imagination part: |Δ_real| (the same residual on the encoded real path) vs |Δ − Δ_real|, and
Proposition 1's |C| vs |I|, on clean and on hallucinated steps; (c) Spearman correlations between signals; (d) share of
hallucinated L_ret steps where Ac cancelled (ρ < 0.3) and the AUROC of Ac vs T on them; (e) empirical check of the bounds
in the theory note (Ac ≥ |Σ γ^k I-part| − Σ γ^k |critic part| on every window).

## E2 — which signals are needed (claims)

Pool: the 14 signals plus the sign set. On the **development** robots (grounded, L_ret):

- Forward selection: start from the empty set (extras only) and add, one at a time, the signal that most raises the mean
  development AUROC. S* = the shortest prefix whose mean development AUROC is ≥ full-14 − 0.01. Recorded before the exam.
- Fixed "prof path", reported as is: {A}, {A, Ac}, {A, Ac, A⁻, P, N, T, ρ}, then the forward order.
- Drop-one, group ablations (one-step {A, Ab, Ao, At}; multi-step {A2, A3, A5, A8}; cumulative/anchored {Ac, Acb, Aa};
  spread {B, E, P}) and permutation importance: descriptive.

Claims on the **exam** robots (grounded, L_ret):

- **S1 (a small set suffices):** AUROC(S*) − AUROC(full-14): 95% CI lower bound > −0.02.
- **S2 (sign split helps):** AUROC(full-14 + sign set) − AUROC(full-14): 95% CI lower bound > 0.
- **S3 (sign split helps where errors do not cancel):** the same difference as S2 on L_step: CI lower bound > 0.

## E4 — pseudo-reward critics (Horde, reading A) (claims)

Cumulants, fixed by rule in `src/anatomy.py:cumulant_spec` from ManiSkill's state layout: each pose's height, the norm of
each position or "_to_" 3-vector (distances), gripper opening, arm speed, each scalar entry (e.g. is_grasped), plus the
task reward itself; all standardised. For each cumulant: one next-cumulant predictor ĉ and an ensemble of K = 5
independently initialised GVFs G^k (γ = the task discount), trained on the newest 3000 stored training episodes with the
world model and policy frozen (20 000 updates). Along every imagined rollout:
Δ^{c,k}_t = ĉ_t + γ G^k(ẑ_{t+1}, π) − G^k(ẑ_t, a_t).

Features (scale per cumulant = calibration median of |Δ^c|): per step, over cumulants, max and mean of the scaled
ensemble-mean |Δ^c|, of the scaled anchored residual, and of the scaled head spread std_k Δ^{c,k}; plus the
reward-cumulant ensemble's |Δ| and spread. "Horde set" = these 8 columns (each with its running max).

- **H1 (adds to the audit):** exam, L_ret: AUROC(full-14 + Horde set) − AUROC(full-14): CI lower bound > 0.
- **H2 (sees what the reward misses):** the same difference on L_lat: CI lower bound > 0.
- **H3 (reward-free):** exam, L_ret: trees on the Horde set without the reward cumulant and without any task-critic
  signal reach mean AUROC ≥ 0.70 (the 2026-10 pilot's level with all-dims cumulants and one GVF each).

## E3 — stochastic worlds (claims at the end)

Noise: executed action = clip(a + σε, −1, 1), ε ~ N(0, I), on PushCube and StackCube (scenes that are not rebuilt, so the
simulator state can be saved and restored exactly). The recorded action is the commanded one.

- Smoke note (2026-11-23, before any full run): restoring the simulator state is exact for random actions (0 of 38 windows
  differ, Push and Stack), but with the robot's own contact-rich actions ~4% of windows (3 of 78) diverge after contact at
  σ = 0. So σ = 0 also gets K = 16 branches and is reported as the simulator's own noise floor.
- **E3a (test-time noise):** grounded Push s10/s40/s50, Stack s10/s20/s30/s40/s50 (8 robots trained without noise),
  σ ∈ {0, 0.1, 0.2}. 50 new episodes per σ (seeds 7000+), collected under noise. From every window start the 12 actions are
  replayed K = 16 times from the saved simulator state with fresh noise.
- **E3b (trained under noise):** new grounded robots trained with σ = 0.1 and σ = 0.2: Push (200k steps) and Stack (500k)
  × seeds 80/81/82 (12 robots), evaluated at their own σ. Development: seed 80; exam: seeds 81, 82 (8 robots).

Measured at real starts (one step), the identity Δ_0 = c + m + j with critic part c = mean_k[r_k + γV(z¹_k)] − Q(z_0, a_0),
model part m = r̂ + γV(ẑ_1) − [mean_k r_k + γV(z̄_1)] (z̄_1 = mean of the encoded outcomes) and Jensen part
j = γ[V(z̄_1) − mean_k V(z¹_k)]; and the noise spread σ_ξ = std_k[r_k + γV(z¹_k)]. Labels: single-sample L_ret (branch 0,
as before) and the distribution label L_exp = |imagined − mean_k real| partial return (thresholds as above). Ceiling:
AUROC of the oracle score L_exp itself against single-sample labels.

Descriptive: shares of |c|, |m|, |j| and σ_ξ in |Δ_0| on clean and hallucinated steps vs σ; ceiling AUROC vs σ; detector
AUROC vs σ for each label. Claims (E3b exam robots):

- **T1 (critic part is no longer negligible):** on clean steps at σ = 0.2, median (|c| + |j| + σ_ξ) / |Δ_0| > 0.5 in at least
  3 of 4 exam robots, and larger than at σ = 0 (E3a, same task) in all of them. (A finding either way; it is the prof's question.)
- **T2 (the audit survives noise):** LBA AUROC on L_exp ≥ 0.75 at σ = 0.1 (mean over the 4 exam robots).
- **T3 (noise-aware labels help):** LBA trained on L_exp labels vs single-sample labels, both scored on L_exp: mean
  difference > 0 over the 8 exam robots (σ = 0.1 and 0.2), 95% CI lower bound > 0.

## What is not changed

The detector's design and its published results stay as they are. A new detector variant (e.g. S*, or the sign set)
would be a separate, later pre-registration with its own held-out robots.
