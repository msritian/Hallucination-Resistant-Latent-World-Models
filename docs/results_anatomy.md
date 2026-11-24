# Detector anatomy (E1, E2, E4): results

Pre-registration `docs/preregistration_detector_anatomy.md` (commit 6b93fef, before any full run). Cluster 9053324,
15 robot pairs; full tables in `docs/results_anatomy/dev.md` (8 development robots) and `exam.md` (7 exam robots +
7 stock replications). E3 (stochastic worlds) is reported separately.

## Verdicts (grounded exam robots, n = 7, 95% bootstrap CI over robots)

| Claim | Result | Verdict |
| :-- | :-- | :-- |
| S1: a small set suffices, S* = {A3, Nc} (chosen on dev) vs full-14 | 0.848 vs 0.827, +0.021 [−0.003, +0.048] | PASS (non-inferior) |
| S2: + sign set {A⁻, P, N, T, ρ} helps (L_ret) | +0.003 [−0.002, +0.008] | FAIL |
| S3: + sign set helps (L_step) | +0.007 [−0.001, +0.014], 6/7 | FAIL |
| H1: + Horde pseudo-reward critics helps (L_ret) | −0.017 [−0.031, −0.004], 1/7 | FAIL (it hurts) |
| H2: + Horde helps on latent errors (L_lat) | +0.011 [+0.000, +0.021], 5/7 | PASS |
| H3: Horde alone, reward-free, ≥ 0.70 | 0.694 | FAIL (just) |

Stock replication (no verdict): S1 +0.003 (non-inferior); S2/S3 ≈ 0; H1 +0.011 n.s.; H2 +0.030 [+0.015, +0.049], 7/7; H3 0.718.

## What E1 shows (exam robots; dev agrees)

1. **Two signals carry the detector.** A 3-step residual plus the cumulative under-estimate N match all 14 signals.
   Forward selection on dev rose 0.793 → 0.808 → 0.818 (A3, Nc, Pc) and then flattened; drop-one removes ≤ 0.004 for
   every signal, and groups ≤ 0.005. The 14 signals are highly redundant: Spearman Aa–A8 0.94, Ac–T 0.91, A3–A2 0.84.
2. **A alone is weak; summing over steps is what helps.** Raw AUROC on L_ret: A 0.723, A3 0.765, A8 0.797, Aa 0.797,
   Ac 0.780, T 0.827 (best single signal). The optimism-only Ao is near chance (0.570).
3. **Over and under need different signals.** 61% of hallucinations are optimistic. The cumulative over-estimate P
   catches optimistic ones (0.814 vs pessimistic 0.722); the under-estimate N catches pessimistic ones (0.845 vs 0.560).
   T, which keeps both without cancelling, is good on both (0.821 / 0.806). Ac is good on optimistic (0.801) and weaker
   on pessimistic (0.706).
4. **Ac cancellation is real but rare.** On 14% of hallucinated steps over- and under-estimates cancel (ρ < 0.3). There
   Ac is at chance (0.494) while T keeps 0.832 (dev: 0.366 vs 0.736). Because it is rare, it barely moves the trees (S2).
5. **Critic part vs imagination part (deterministic world).** On clean steps the critic's own real-path residual is about
   twice the imagination part (0.093 vs 0.059 median): clean alarms are critic noise. On hallucinated steps the
   imagination part dominates (0.362 vs 0.291; Prop. 1: |I| 3.02 vs |C| 1.68). Only ~10% of hallucinated steps satisfy
   the strict Ac guarantee (imagination part > 2 × summed critic floor), so in practice the detector works far beyond
   what the worst-case bound guarantees.
6. **Pseudo-reward critics see state errors, not reward errors.** Alone they detect latent errors very well (head spread
   0.909, best of any signal on L_lat) but reward hallucinations only moderately (≈ 0.70). Added to the trees they help
   on L_lat (H2) and slightly hurt on L_ret (H1; 16 extra columns over 25 calibration episodes, likely overfitting).

## Not changed

The published detector stays as is. A slimmer detector ({A3, N, P}) or a Horde-augmented detector for latent errors
would be a separate pre-registration with new held-out robots.
