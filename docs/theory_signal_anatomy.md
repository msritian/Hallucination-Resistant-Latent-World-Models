# Theory note: what the residual signals measure, in deterministic and stochastic worlds

Companion to `docs/preregistration_detector_anatomy.md` (meeting pointers 1 and 4, 2026-11-16). Notation as in
`docs/theory_anchored_vs_ensemble.md`: encoder h, deterministic latent dynamics d, reward head R, critic Q, value
V(z) = Q(z, π(z)), discount γ. An imagined rollout from the real start z₀ = h(s₀) along actions a₀..a_t gives
ẑ_{k+1} = d(ẑ_k, a_k), and the one-step residual

    Δ_k = R(ẑ_k, a_k) + γ V(ẑ_{k+1}) − Q(ẑ_k, a_k).

The signals are A = |Δ|, Ao = A⁺ = max(Δ, 0), A⁻ = max(−Δ, 0), Ac_t = |Σ_{k≤t} γ^k Δ_k|,
P_t = Σ γ^k A⁺_k, N_t = Σ γ^k A⁻_k, T_t = P_t + N_t, ρ_t = Ac_t / T_t, and the anchored
Aa_t = |Q(z₀, a₀) − Ĝ_t| with Ĝ_t = Σ_{k≤t} γ^k R(ẑ_k, a_k) + γ^{t+1} V(ẑ_{t+1}).

## 1. Stochastic worlds: a three-way split (pointer 1)

Let the true next state be random, s₁ ~ P(·|s₀, a₀), with encoded outcomes z¹ = h(s₁), true reward r₀, and mean outcome
z̄₁ = E[z¹]. TD-MPC2's critic is trained on single-sample targets, so at best it learns the expectation. Define

    c = E[r₀ + γ V(z¹)] − Q(z₀, a₀)                 critic part (the critic's Bellman error under the TRUE dynamics)
    m = R(z₀, a₀) + γ V(ẑ₁) − (E r₀ + γ V(z̄₁))       model part (prediction vs the mean outcome)
    j = γ [V(z̄₁) − E V(z¹)]                          Jensen part (a deterministic model in a random world)

**Identity.** Δ₀ = c + m + j exactly (the extra terms cancel pairwise). In a deterministic world j = 0 and z̄₁ = z¹.

**Jensen bound.** If V is twice differentiable with ‖∇²V‖ ≤ β on the support of z¹, then by Taylor's theorem around z̄₁,

    |j| ≤ ½ γ β E‖z¹ − z̄₁‖² = ½ γ β tr Cov(z¹).

So j is large only where V is curved *and* outcomes spread: contacts, grasps and table edges, which are also where
model error is large. Note that j is a real decision error, not a nuisance. A planner using a mean-predicting model
believes V(z̄₁) while the robot will get E V(z¹). A detector should flag it, and a label built on expected returns counts it.

**Where the noise enters.** The alarm itself has no sampling noise: Δ and Aa are functions of the imagination and the
critic only. Write Q(z₀, a₀) − Ĝ_t = C̄_t − Ī_t with C̄_t = Q(z₀, a₀) − E G_t (the critic floor against EXPECTED real
returns) and Ī_t = Ĝ_t − E G_t (imagination error, model and Jensen parts together). Proposition 1 then holds with
expectations:

    | |Ī_t| − |C̄_t| |  ≤  Aa_t  ≤  |Ī_t| + |C̄_t|.

Noise enters at two other places.
- **Training the critic.** Single-sample targets make the critic harder to fit, so C̄_t may grow with σ. That is pointer 1's
  worry, and E3 measures it directly as |c| on clean steps.
- **The labels.** The answer key compares Ĝ_t with ONE realised return G_t = E G_t + ξ_t, with
  Var ξ_t = Σ_{k≤t} γ^{2k} σ²_{ξ,k}. The single-sample label is |Ī_t − ξ_t|. Its noise grows like √t. Even the oracle
  score |Ī_t| cannot reach AUROC 1 against it: the **label-noise ceiling**, which E3 measures as the AUROC of the oracle
  against single-sample labels. With Gaussian ξ_t of standard deviation s_t, a window with true error |Ī_t| = u is labelled
  hallucinated with probability Φ((u − τ)/s_t) + Φ((−u − τ)/s_t). The ceiling falls as s_t / τ grows.

**Consequence for "critic error dominates".** Detection is guaranteed (Aa above every clean window) when
|Ī_t| > |C̄_t| + max_clean Aa. In a stochastic world this can fail for two separate reasons, and E3 tells them apart:
(i) the critic floor rises (|c| large on clean steps), or (ii) the labels become unreliable (low ceiling). A drop in AUROC
under (ii) is not the detector's fault, which is why E3 also scores against the distribution label L_exp.

## 2. Cancellation in Ac, and the sign split (pointers 2 and 4)

Split each residual into an imagination part and a critic part, Δ_k = m_k + e_k. (In the data, e_k is the same residual
on the encoded real path, Δ_real; m_k = Δ_k − Δ_real_k.) Let S_t = Σ_{k≤t} γ^k and S²_t = Σ_{k≤t} γ^{2k}.

**Bound 1 (Ac sees consistent drift).** If all m_k have the same sign,

    Σ γ^k |m_k| − Σ γ^k |e_k|  ≤  Ac_t  ≤  Σ γ^k |m_k| + Σ γ^k |e_k|.

**Bound 2 (Ac is blind to cancelling errors).** For any magnitudes |m_k| there are sign patterns with Σ γ^k m_k = 0. Then
Ac_t ≤ Σ γ^k |e_k|, the same as a clean window. Example: +3 at step 2 and −3 at step 3 give Ac ≈ 0. No lower bound on Ac
in terms of Σ|m_k| exists.

**Bound 3 (T sees every error, whatever the signs).** Since | |m + e| − |m| | ≤ |e| step by step,

    Σ γ^k |m_k| − Σ γ^k |e_k|  ≤  T_t  ≤  Σ γ^k |m_k| + Σ γ^k |e_k|.

**The trade-off (why Ac was designed, and what it costs).** Take a clean window (m = 0) with independent, zero-mean critic
errors of spread s.

| | clean-window level | growth with horizon | response to a small steady drift m_k = μ ≪ s | response to cancelling errors |
| :-- | :-- | :-- | :-- | :-- |
| Ac | ≈ s √(S²_t) | √t | linear: ≈ μ S_t, SNR grows like √t | none (Bound 2) |
| T | E\|e\| · S_t | t | quadratic: (E\|μ + e\| − E\|e\|) S_t ≈ μ² f_e(0) S_t | full (Bound 3) |
| P (over only) | E e⁺ · S_t | t | linear for optimistic drift | partial |

So Ac is the right statistic for small, steady drift: the critic noise cancels and the drift adds up, as in a CUSUM test.
T is the right statistic for large errors of either sign, and it cannot be fooled by cancellation. Neither dominates the
other. (P_t, N_t) carries both, since Ac = |P − N| and T = P + N, so giving the trees P and N (or Ac and T) is lossless for
any rule based on Ac and T. ρ = Ac/T separates "steady drift" (ρ → 1) from "noise or cancellation" (ρ small). T then
separates clean noise (T small) from cancelling hallucinations (T large).

**If the critic is biased** (E e_k = b ≠ 0), Ac's clean-window level grows like |b| S_t, linearly. That is why the
bias-corrected Acb (b estimated as the median residual on clean calibration steps) exists. The same correction applies to P and N.

**Labels cancel too.** The main answer key L_ret = |Σ γ^j (r̂_{j+1} − r_{j+1})| has the same structure as Ac on reward
errors. A cancelling pair of reward errors is labelled clean. For planning this is arguably correct (only the summed
return is compared across plans), but it means Ac is matched to L_ret, A to L_step, and T to neither. E1 therefore grades
every signal under L_ret, L_step and L_lat.

## 3. Why the sign matters for planning

The planner keeps the candidate with the largest imagined return. With imagined returns Ĝ⁽ⁱ⁾ = G⁽ⁱ⁾ + Ī⁽ⁱ⁾, the
selected plan's error satisfies E[Ī⁽ⁱ*⁾] ≥ 0 (winner's curse; strict when errors vary across candidates). Over-estimates
are therefore selected for, and under-estimates selected against. An under-estimated plan is simply not chosen. That
costs a missed opportunity, not a wrong commitment. Prediction (tested in E1 by the L_ret+ / L_ret− split): over-estimate
signals (A⁺, P) carry the optimistic hallucinations, and these are the decision-relevant ones. Earlier data agree: top-ranked
plans are optimistic by +1.87 on average (Part 1).
