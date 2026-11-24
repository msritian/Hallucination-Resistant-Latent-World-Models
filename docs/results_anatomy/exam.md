# Detector anatomy — exam robots (7 grounded; stock replication 7)

S* frozen on the development robots (selection.json) before this run.

## Claims (grounded exam robots)

| Claim | set | reference | difference [95% CI] | robots better | verdict |
| :-- | :-: | :-: | :-: | :-: | :-: |
| S1 S* = {A3, Nc} vs full-14 (L_ret; pass if CI lo > −0.02) | 0.848 | 0.827 | +0.021 [-0.003, +0.048] | 3/7 | PASS |
| S2 full-14 + sign set vs full-14 (L_ret) | 0.830 | 0.827 | +0.003 [-0.002, +0.008] | 4/7 | FAIL |
| S3 full-14 + sign set vs full-14 (L_step) | 0.852 | 0.845 | +0.007 [-0.001, +0.014] | 6/7 | FAIL |
| H1 full-14 + Horde set vs full-14 (L_ret) | 0.810 | 0.827 | -0.017 [-0.031, -0.004] | 1/7 | FAIL |
| H2 full-14 + Horde set vs full-14 (L_lat) | 0.965 | 0.954 | +0.011 [+0.000, +0.021] | 5/7 | PASS |
| H3 reward-free Horde set alone (L_ret; pass if mean ≥ 0.70) | 0.694 | – | – | – | FAIL |

Per robot (L_ret): S*, full-14, full-14 + sign set, full-14 + Horde

| Robot | S* | full-14 | + sign set | + Horde |
| :-- | :-: | :-: | :-: | :-: |
| seed_grounded_peg_s50/grounded | 0.826 | 0.833 | 0.834 | 0.837 |
| seed_grounded_push_s40/grounded | 0.953 | 0.962 | 0.959 | 0.959 |
| seed_grounded_push_s50/grounded | 0.942 | 0.896 | 0.909 | 0.856 |
| seed_grounded_stack_s40/grounded | 0.786 | 0.738 | 0.749 | 0.735 |
| seed_grounded_stack_s50/grounded | 0.871 | 0.885 | 0.878 | 0.837 |
| seed_grounded_ycb_s40/grounded | 0.829 | 0.833 | 0.831 | 0.820 |
| seed_grounded_ycb_s50/grounded | 0.729 | 0.641 | 0.649 | 0.627 |

## Replication: stock exam robots (no verdict)

| Claim | set | reference | difference [95% CI] | robots better | verdict |
| :-- | :-: | :-: | :-: | :-: | :-: |
| S1 S* = {A3, Nc} vs full-14 (L_ret; pass if CI lo > −0.02) | 0.853 | 0.850 | +0.003 [-0.010, +0.019] | 2/7 | (pass) |
| S2 full-14 + sign set vs full-14 (L_ret) | 0.850 | 0.850 | +0.001 [-0.002, +0.004] | 3/7 | (fail) |
| S3 full-14 + sign set vs full-14 (L_step) | 0.835 | 0.837 | -0.002 [-0.013, +0.005] | 4/7 | (fail) |
| H1 full-14 + Horde set vs full-14 (L_ret) | 0.860 | 0.850 | +0.011 [-0.005, +0.031] | 4/7 | (fail) |
| H2 full-14 + Horde set vs full-14 (L_lat) | 0.945 | 0.915 | +0.030 [+0.015, +0.049] | 7/7 | (pass) |
| H3 reward-free Horde set alone (L_ret; pass if mean ≥ 0.70) | 0.718 | – | – | – | (pass) |

Per robot (L_ret): S*, full-14, full-14 + sign set, full-14 + Horde

| Robot | S* | full-14 | + sign set | + Horde |
| :-- | :-: | :-: | :-: | :-: |
| seed_grounded_peg_s50/stock | 0.711 | 0.732 | 0.731 | 0.734 |
| seed_grounded_push_s40/stock | 0.882 | 0.889 | 0.885 | 0.883 |
| seed_grounded_push_s50/stock | 0.921 | 0.929 | 0.936 | 0.947 |
| seed_grounded_stack_s40/stock | 0.920 | 0.925 | 0.921 | 0.917 |
| seed_grounded_stack_s50/stock | 0.862 | 0.817 | 0.820 | 0.882 |
| seed_grounded_ycb_s40/stock | 0.835 | 0.838 | 0.844 | 0.827 |
| seed_grounded_ycb_s50/stock | 0.836 | 0.818 | 0.817 | 0.833 |

# E1 on the exam robots (grounded)

## E1 — signal anatomy

### (a) Each signal alone (raw, no trees): mean AUROC over robots

| Signal | L_ret | L_step | L_lat | optimistic (L_ret+) | pessimistic (L_ret−) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| A | 0.723 | 0.731 | 0.753 | 0.698 | 0.735 |
| Aa | 0.797 | 0.818 | 0.818 | 0.803 | 0.754 |
| Ac | 0.780 | 0.770 | 0.813 | 0.801 | 0.706 |
| Ab | 0.726 | 0.731 | 0.766 | 0.689 | 0.756 |
| Acb | 0.782 | 0.777 | 0.817 | 0.779 | 0.756 |
| P | 0.729 | 0.730 | 0.807 | 0.689 | 0.751 |
| B | 0.703 | 0.729 | 0.743 | 0.656 | 0.705 |
| E | 0.371 | 0.407 | 0.259 | 0.435 | 0.248 |
| At | 0.718 | 0.714 | 0.769 | 0.670 | 0.757 |
| Ao | 0.570 | 0.561 | 0.551 | 0.613 | 0.470 |
| A2 | 0.749 | 0.748 | 0.784 | 0.735 | 0.746 |
| A3 | 0.765 | 0.775 | 0.805 | 0.757 | 0.747 |
| A5 | 0.787 | 0.806 | 0.827 | 0.783 | 0.764 |
| A8 | 0.797 | 0.820 | 0.829 | 0.802 | 0.759 |
| Am | 0.567 | 0.575 | 0.601 | 0.520 | 0.650 |
| Pc | 0.792 | 0.775 | 0.852 | 0.814 | 0.722 |
| Nc | 0.653 | 0.691 | 0.742 | 0.560 | 0.845 |
| Tc | 0.827 | 0.824 | 0.890 | 0.821 | 0.806 |
| rho | 0.456 | 0.420 | 0.370 | 0.551 | 0.249 |
| h_max | 0.666 | 0.701 | 0.872 | 0.634 | 0.733 |
| h_mean | 0.670 | 0.698 | 0.882 | 0.641 | 0.735 |
| ha_max | 0.672 | 0.701 | 0.839 | 0.640 | 0.737 |
| ha_mean | 0.675 | 0.694 | 0.847 | 0.651 | 0.733 |
| hs_max | 0.699 | 0.727 | 0.901 | 0.656 | 0.769 |
| hs_mean | 0.707 | 0.731 | 0.909 | 0.665 | 0.777 |
| hr | 0.691 | 0.712 | 0.807 | 0.663 | 0.735 |
| hr_s | 0.721 | 0.728 | 0.886 | 0.677 | 0.777 |

Share of L_ret hallucinations that are optimistic (imagined > real): 0.61.

### (b) Critic part vs imagination part of the one-step residual (median, mean over robots)

| Steps | \|Δ_real\| (critic, real path) | \|Δ − Δ_real\| (imagination) | ratio critic / imagination | \|C\| (Prop. 1) | \|I\| (Prop. 1) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| clean (L_ret negative) | 0.093 | 0.059 | 1.998 | 0.214 | 0.097 |
| hallucinated (L_ret positive) | 0.291 | 0.362 | 0.749 | 1.684 | 3.018 |

### (c) Redundancy: Spearman correlation between signals (pooled test steps, mean over robots)

| | A | Ao | Am | Ab | At | A2 | A3 | A5 | A8 | Aa | Ac | Acb | Tc | rho | P | B | E |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| A | 1.00 | 0.67 | -0.01 | 0.75 | 0.66 | 0.75 | 0.68 | 0.58 | 0.50 | 0.48 | 0.54 | 0.42 | 0.57 | 0.13 | 0.70 | 0.57 | -0.17 |
| Ao | 0.67 | 1.00 | -0.49 | 0.34 | 0.23 | 0.48 | 0.43 | 0.36 | 0.32 | 0.30 | 0.40 | 0.22 | 0.31 | 0.41 | 0.39 | 0.28 | -0.02 |
| Am | -0.01 | -0.49 | 1.00 | 0.21 | 0.24 | 0.02 | 0.03 | 0.03 | 0.04 | 0.03 | -0.01 | 0.08 | 0.09 | -0.32 | 0.10 | 0.11 | -0.10 |
| Ab | 0.75 | 0.34 | 0.21 | 1.00 | 0.72 | 0.60 | 0.54 | 0.47 | 0.40 | 0.38 | 0.42 | 0.48 | 0.48 | -0.06 | 0.66 | 0.53 | -0.24 |
| At | 0.66 | 0.23 | 0.24 | 0.72 | 1.00 | 0.59 | 0.55 | 0.50 | 0.44 | 0.42 | 0.45 | 0.43 | 0.52 | -0.10 | 0.67 | 0.58 | -0.21 |
| A2 | 0.75 | 0.48 | 0.02 | 0.60 | 0.59 | 1.00 | 0.83 | 0.72 | 0.63 | 0.59 | 0.57 | 0.46 | 0.60 | 0.13 | 0.64 | 0.54 | -0.18 |
| A3 | 0.68 | 0.43 | 0.03 | 0.54 | 0.55 | 0.83 | 1.00 | 0.83 | 0.72 | 0.69 | 0.62 | 0.50 | 0.64 | 0.12 | 0.61 | 0.52 | -0.20 |
| A5 | 0.58 | 0.36 | 0.03 | 0.47 | 0.50 | 0.72 | 0.83 | 1.00 | 0.86 | 0.82 | 0.69 | 0.58 | 0.72 | 0.10 | 0.55 | 0.47 | -0.19 |
| A8 | 0.50 | 0.32 | 0.04 | 0.40 | 0.44 | 0.63 | 0.72 | 0.86 | 1.00 | 0.95 | 0.76 | 0.63 | 0.78 | 0.09 | 0.49 | 0.42 | -0.17 |
| Aa | 0.48 | 0.30 | 0.03 | 0.38 | 0.42 | 0.59 | 0.69 | 0.82 | 0.95 | 1.00 | 0.78 | 0.65 | 0.79 | 0.09 | 0.46 | 0.40 | -0.15 |
| Ac | 0.54 | 0.40 | -0.01 | 0.42 | 0.45 | 0.57 | 0.62 | 0.69 | 0.76 | 0.78 | 1.00 | 0.74 | 0.92 | 0.22 | 0.52 | 0.44 | -0.11 |
| Acb | 0.42 | 0.22 | 0.08 | 0.48 | 0.43 | 0.46 | 0.50 | 0.58 | 0.63 | 0.65 | 0.74 | 1.00 | 0.76 | 0.01 | 0.45 | 0.37 | -0.19 |
| Tc | 0.57 | 0.31 | 0.09 | 0.48 | 0.52 | 0.60 | 0.64 | 0.72 | 0.78 | 0.79 | 0.92 | 0.76 | 1.00 | -0.03 | 0.59 | 0.50 | -0.16 |
| rho | 0.13 | 0.41 | -0.32 | -0.06 | -0.10 | 0.13 | 0.12 | 0.10 | 0.09 | 0.09 | 0.22 | 0.01 | -0.03 | 1.00 | -0.04 | -0.04 | 0.12 |
| P | 0.70 | 0.39 | 0.10 | 0.66 | 0.67 | 0.64 | 0.61 | 0.55 | 0.49 | 0.46 | 0.52 | 0.45 | 0.59 | -0.04 | 1.00 | 0.75 | -0.24 |
| B | 0.57 | 0.28 | 0.11 | 0.53 | 0.58 | 0.54 | 0.52 | 0.47 | 0.42 | 0.40 | 0.44 | 0.37 | 0.50 | -0.04 | 0.75 | 1.00 | -0.20 |
| E | -0.17 | -0.02 | -0.10 | -0.24 | -0.21 | -0.18 | -0.20 | -0.19 | -0.17 | -0.15 | -0.11 | -0.19 | -0.16 | 0.12 | -0.24 | -0.20 | 1.00 |

### (d) Cancellation in Ac

| Quantity | mean over robots |
| :-- | :-: |
| hallucinated steps where Ac cancelled (ρ < 0.3) | 0.142 |
| AUROC on those: Ac | 0.494 |
| AUROC on those: T (total variation) | 0.832 |
| hallucinated steps with an Ac guarantee (imagination part > 2 × summed critic floor) | 0.103 |
