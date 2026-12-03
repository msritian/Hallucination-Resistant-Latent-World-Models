# Live imagined regret (IRl): results

Pre-registration: docs/preregistration_live_ir.md (with amendment 1: AdaReP-style gate ADR, arXiv 2606.23079, claims L4-L5),
committed before any result. 12 grounded robots (PickCube, PokeCube, PullCubeTool, LiftPegUpright; seeds 70-72). Score = task success over the
evaluation episodes. k = actions committed open-loop; IR = imagined-regret gate decided once per chunk; IRl = the same gate
re-evaluated after every executed action; PE = prediction-error gate; ADR = drift x sensitivity gate.

## Verdicts

| Claim | Comparison | Mean difference [95% CI] | Verdict |
| :-- | :-- | :-: | :-: |
| L1 | IRl@4 − PE@4 | +0.006 | FAIL |
| L2 | IRl@6 − PE@6 | +0.028 [+0.009, +0.049] | PASS |
| L3 | IRl@4 − IR@4 | +0.012 | FAIL |
| L4 | IRl@4 − ADR@4 | +0.021 [+0.003, +0.038] | PASS |
| L5 | IRl@6 − ADR@6 | +0.036 [+0.015, +0.057] | PASS |

Reading: re-checking imagined regret during the commitment helps most at long commitments (6 actions) and beats the
AdaReP-style gate at 4 and 6; at 4 actions it ties the simple prediction-error gate and plain IR. ADR@6 ties PE@6 (+0.002).
Replanning every step (k1) remains best; no gate recovers it.

## Full output (src/tools/live_report.py)

```
part N: 12 robots

robot                               k1      k2      k4      k6 random@4    IR@2    IR@4    IR@6    PE@2    PE@4    PE@6   IRl@2   IRl@4   IRl@6   ADR@2   ADR@4   ADR@6
la_lift_s70                      0.950   0.970   0.960   0.910   0.930   1.000   0.970   0.980   0.980   0.960   0.980   0.930   0.980   0.970   0.990   1.000   0.980
la_lift_s71                      0.970   0.950   0.950   0.840   0.940   0.980   0.960   0.870   0.950   0.940   0.910   0.990   0.980   0.970   0.990   0.920   0.880
la_lift_s72                      0.840   0.770   0.680   0.630   0.700   0.910   0.830   0.700   0.880   0.850   0.730   0.900   0.830   0.750   0.860   0.770   0.740
la_pick_s70                      0.950   0.970   0.940   0.900   0.890   0.970   0.930   0.920   0.990   0.980   0.950   1.000   0.970   0.930   0.970   0.940   0.930
la_pick_s71                      0.980   0.970   0.910   0.900   0.910   1.000   0.970   0.930   0.970   0.980   0.900   0.980   1.000   0.970   0.990   0.970   0.920
la_pick_s72                      0.910   0.930   0.910   0.840   0.930   0.980   0.940   0.940   0.970   0.970   0.960   0.920   0.900   0.910   0.980   0.920   0.960
la_poke_s70                      0.900   0.900   0.850   0.730   0.850   0.900   0.900   0.850   0.910   0.900   0.790   0.900   0.920   0.910   0.900   0.880   0.790
la_poke_s71                      0.970   0.980   0.960   0.950   0.950   0.990   0.970   0.930   0.980   0.980   0.960   0.950   0.960   0.960   0.990   0.940   0.940
la_poke_s72                      0.950   0.960   0.940   0.930   0.920   0.980   0.960   0.970   0.990   0.950   0.890   0.970   0.980   0.970   0.950   0.970   0.890
la_pull_s70                      0.960   0.940   0.920   0.880   0.980   0.960   0.960   0.870   0.970   0.940   0.930   0.970   0.970   0.970   0.980   0.970   0.890
la_pull_s71                      0.980   0.990   0.960   0.900   0.880   0.980   0.980   0.900   0.970   0.960   0.960   0.990   0.980   0.970   0.980   0.950   0.950
la_pull_s72                      0.980   0.980   0.960   0.950   0.950   0.990   0.960   0.950   1.000   0.990   0.950   1.000   1.000   0.970   0.980   0.990   0.950
mean                             0.945   0.942   0.912   0.863   0.902   0.970   0.944   0.901   0.963   0.950   0.909   0.958   0.956   0.938   0.963   0.935   0.902

claims:
L1  IRl@4 - PE@4           +0.006 [-0.010, +0.022]  better 8, worse 4  FAIL
L2  IRl@6 - PE@6           +0.028 [+0.009, +0.049]  better 8, worse 3  PASS
L3  IRl@4 - IR@4           +0.012 [-0.006, +0.028]  better 8, worse 2  FAIL
L4  IRl@4 - ADR@4          +0.021 [+0.003, +0.038]  better 9, worse 2  PASS
L5  IRl@6 - ADR@6          +0.036 [+0.015, +0.057]  better 9, worse 2  PASS

reported:
    IRl@2 - k1             +0.013 [-0.003, +0.031]  better 8, worse 2  
    IRl@2 - k2             +0.016 [-0.001, +0.033]  better 7, worse 3  
    IRl@2 - PE@2           -0.005 [-0.020, +0.010]  better 5, worse 5  
    IRl@2 - IR@2           -0.012 [-0.026, +0.002]  better 5, worse 6  
    IRl@4 - k4             +0.044 [+0.026, +0.063]  better 10, worse 1  
    IRl@6 - k6             +0.074 [+0.053, +0.096]  better 12, worse 0  
    IRl@4 - random@4       +0.053 [+0.034, +0.073]  better 10, worse 2  
    PE@2 - k2              +0.021 [+0.005, +0.037]  better 8, worse 1  
    PE@6 - k6              +0.046 [+0.023, +0.068]  better 9, worse 1  
    ADR@4 - PE@4           -0.015 [-0.032, +0.002]  better 3, worse 8  
    ADR@6 - PE@6           -0.007 [-0.029, +0.013]  better 2, worse 5  
    ADR@2 - k1             +0.018 [+0.003, +0.034]  better 8, worse 0  
    IRl@2 - ADR@2          -0.005 [-0.019, +0.009]  better 5, worse 5  
    k1 - k4                +0.033 [+0.014, +0.053]  better 10, worse 1  

part check: 12 robots

robot                               k1      k2      k4      k6 random@4    IR@2    IR@4    IR@6   IRs@4   IRs@6    PE@2    PE@4    PE@6   IRl@2   IRl@4   IRl@6   ADR@2   ADR@4   ADR@6
lac_mat_grounded_push_s60        0.960   0.960   0.900   0.940   0.930   0.960   0.950   0.960   0.980   0.940   0.970   0.920   0.920   0.970   0.950   0.960   0.960   0.930   0.920
lac_mat_grounded_push_s61        0.990   0.960   0.910   0.930   0.910   0.950   0.960   0.970   1.000   0.970   0.980   0.970   0.950   0.970   0.970   0.980   0.940   0.970   0.970
lac_mat_grounded_push_s62        0.980   0.990   0.990   0.960   0.960   0.980   0.980   0.970   0.990   0.970   1.000   0.980   0.970   1.000   0.980   0.960   1.000   0.960   0.990
lac_mat_grounded_stack_s60       0.840   0.700   0.620   0.420   0.500   0.810   0.660   0.460   0.780   0.660   0.760   0.640   0.360   0.750   0.640   0.510   0.760   0.640   0.390
lac_mat_grounded_stack_s61       0.740   0.670   0.570   0.330   0.430   0.740   0.570   0.450   0.690   0.620   0.790   0.650   0.450   0.790   0.720   0.650   0.780   0.600   0.330
lac_mat_grounded_stack_s62       0.900   0.830   0.730   0.500   0.560   0.830   0.740   0.660   0.880   0.740   0.910   0.760   0.710   0.830   0.820   0.770   0.880   0.610   0.510
lac_mat_grounded_ycb_s60         0.290   0.250   0.190   0.190   0.190   0.310   0.230   0.160   0.190   0.200   0.360   0.240   0.160   0.250   0.250   0.200   0.290   0.230   0.240
lac_mat_grounded_ycb_s61         0.380   0.350   0.320   0.250   0.270   0.430   0.380   0.320   0.330   0.320   0.420   0.250   0.320   0.380   0.310   0.290   0.400   0.340   0.270
lac_mat_grounded_ycb_s62         0.400   0.390   0.310   0.270   0.300   0.380   0.350   0.280   0.360   0.290   0.380   0.340   0.270   0.400   0.340   0.250   0.350   0.420   0.220
lac_seed_grounded_push_s50       0.980   0.980   0.940   0.860   0.900   0.950   0.960   0.890   0.950   0.900   0.970   0.940   0.900   0.970   0.970   0.920   0.960   0.960   0.870
lac_seed_grounded_stack_s50      0.880   0.850   0.710   0.500   0.560   0.820   0.740   0.660   0.830   0.630   0.860   0.710   0.440   0.840   0.790   0.750   0.890   0.580   0.450
lac_seed_grounded_ycb_s50        0.580   0.410   0.430   0.350   0.410   0.560   0.490   0.390   0.500   0.440   0.560   0.450   0.350   0.510   0.390   0.430   0.550   0.470   0.330
mean                             0.743   0.695   0.635   0.542   0.577   0.727   0.667   0.598   0.707   0.640   0.747   0.654   0.567   0.722   0.678   0.639   0.730   0.642   0.541

comparisons:
    IRl@4 - PE@4           +0.023 [-0.005, +0.052]  better 7, worse 1  
    IRl@6 - PE@6           +0.072 [+0.042, +0.102]  better 9, worse 3  
    IRl@4 - IR@4           +0.010 [-0.017, +0.038]  better 6, worse 4  
    IRl@4 - ADR@4          +0.035 [+0.007, +0.064]  better 7, worse 3  
    IRl@6 - ADR@6          +0.098 [+0.068, +0.128]  better 10, worse 2  

reported:
    IRl@2 - k1             -0.022 [-0.046, +0.003]  better 3, worse 7  
    IRl@2 - k2             +0.027 [-0.001, +0.053]  better 8, worse 2  
    IRl@2 - PE@2           -0.025 [-0.050, -0.000]  better 1, worse 7  
    IRl@2 - IR@2           -0.005 [-0.030, +0.021]  better 7, worse 4  
    IRl@4 - k4             +0.042 [+0.013, +0.071]  better 9, worse 3  
    IRl@6 - k6             +0.098 [+0.068, +0.127]  better 10, worse 1  
    IRl@4 - random@4       +0.101 [+0.072, +0.130]  better 11, worse 1  
    IRl@4 - IRs@4          -0.029 [-0.055, -0.003]  better 3, worse 9  
    IRl@6 - IRs@6          -0.001 [-0.028, +0.028]  better 6, worse 5  
    PE@2 - k2              +0.052 [+0.026, +0.077]  better 10, worse 2  
    PE@6 - k6              +0.025 [-0.003, +0.054]  better 6, worse 4  
    ADR@4 - PE@4           -0.012 [-0.040, +0.017]  better 5, worse 5  
    ADR@6 - PE@6           -0.026 [-0.055, +0.003]  better 5, worse 6  
    ADR@2 - k1             -0.013 [-0.037, +0.011]  better 4, worse 6  
    IRl@2 - ADR@2          -0.008 [-0.033, +0.017]  better 5, worse 6  
    k1 - k4                +0.108 [+0.083, +0.134]  better 11, worse 1  

part stock: 9 robots

robot                               k1      k2      k4      k6 random@4    IR@2    IR@4    IR@6    PE@2    PE@4    PE@6   IRl@2   IRl@4   IRl@6   ADR@2   ADR@4   ADR@6
las_push_s40                     0.960   0.960   0.930   0.960   0.930   0.970   0.980   0.920   0.940   0.940   0.920   0.970   0.960   0.920   0.970   0.890   0.910
las_push_s50                     0.930   0.920   0.940   0.880   0.890   0.920   0.930   0.920   0.930   0.860   0.860   0.930   0.950   0.840   0.930   0.970   0.920
las_stack_s20                    0.700   0.540   0.360   0.320   0.400   0.540   0.330   0.300   0.640   0.460   0.320   0.680   0.490   0.400   0.700   0.420   0.260
las_stack_s30                    0.620   0.580   0.430   0.250   0.370   0.560   0.430   0.280   0.570   0.420   0.260   0.620   0.420   0.280   0.620   0.350   0.270
las_stack_s40                    0.710   0.490   0.400   0.160   0.360   0.530   0.360   0.230   0.590   0.410   0.170   0.510   0.430   0.260   0.530   0.250   0.190
las_stack_s50                    0.700   0.630   0.520   0.280   0.390   0.580   0.430   0.240   0.620   0.380   0.260   0.650   0.530   0.310   0.730   0.400   0.190
las_ycb_s20                      0.360   0.300   0.320   0.280   0.210   0.290   0.250   0.140   0.320   0.270   0.130   0.380   0.190   0.210   0.280   0.280   0.170
las_ycb_s30                      0.290   0.270   0.160   0.160   0.130   0.210   0.240   0.120   0.260   0.200   0.160   0.300   0.210   0.140   0.270   0.220   0.190
las_ycb_s40                      0.210   0.220   0.110   0.130   0.130   0.170   0.100   0.140   0.180   0.120   0.120   0.140   0.150   0.060   0.240   0.090   0.120
mean                             0.609   0.546   0.463   0.380   0.423   0.530   0.450   0.366   0.561   0.451   0.356   0.576   0.481   0.380   0.586   0.430   0.358

comparisons:
    IRl@4 - PE@4           +0.030 [-0.006, +0.066]  better 7, worse 1  
    IRl@6 - PE@6           +0.024 [-0.010, +0.059]  better 5, worse 3  
    IRl@4 - IR@4           +0.031 [-0.003, +0.064]  better 5, worse 4  
    IRl@4 - ADR@4          +0.051 [+0.017, +0.087]  better 6, worse 3  
    IRl@6 - ADR@6          +0.022 [-0.011, +0.056]  better 6, worse 3  

reported:
    IRl@2 - k1             -0.033 [-0.068, +0.002]  better 3, worse 4  
    IRl@2 - k2             +0.030 [-0.007, +0.064]  better 8, worse 1  
    IRl@2 - PE@2           +0.014 [-0.021, +0.051]  better 6, worse 2  
    IRl@2 - IR@2           +0.046 [+0.011, +0.081]  better 6, worse 2  
    IRl@4 - k4             +0.018 [-0.018, +0.053]  better 7, worse 2  
    IRl@6 - k6             -0.000 [-0.036, +0.033]  better 4, worse 5  
    IRl@4 - random@4       +0.058 [+0.022, +0.094]  better 8, worse 1  
    PE@2 - k2              +0.016 [-0.020, +0.052]  better 4, worse 5  
    PE@6 - k6              -0.024 [-0.056, +0.007]  better 2, worse 5  
    ADR@4 - PE@4           -0.021 [-0.056, +0.013]  better 4, worse 5  
    ADR@6 - PE@6           +0.002 [-0.030, +0.033]  better 5, worse 3  
    ADR@2 - k1             -0.023 [-0.058, +0.011]  better 3, worse 3  
    IRl@2 - ADR@2          -0.010 [-0.044, +0.023]  better 2, worse 4  
    k1 - k4                +0.146 [+0.109, +0.182]  better 8, worse 1  
```
