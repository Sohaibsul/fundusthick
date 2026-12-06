# Stage A v8: OCT-Distilled Fundus (ODF) - fundus-only OCT thickness / DME / biomarkers on OLIVES (5 patient folds, out-of-fold)

CST read-out rule chosen on validation folds: odf_f: centre (val r fovea 0.704, centre 0.743); odf_zs: centre (val r fovea 0.663, centre 0.724); odf_f_l1: centre (val r fovea 0.656, centre 0.720); odf_f_vam: centre (val r fovea 0.629, centre 0.699); odf_unet_l1: centre (val r fovea 0.557, centre 0.613); odf_ebr: centre (val r fovea 0.684, centre 0.713); odf_ebrx: centre (val r fovea 0.721, centre 0.746); odf_ebrtok: centre (val r fovea 0.755, centre 0.759); odf_ebrtok_zs: centre (val r fovea 0.758, centre 0.771)

Clinical CST: 759 labelled visits common to all rows (87 patients); CST >= 300 um: 0.12

| Model | map MAE (um, all test visits) | CST r | CST MAE (um, calibrated) | ci-DME AUROC | sens @300 | spec @300 | SD-error rho | AUROC 80% most certain |
|---|---|---|---|---|---|---|---|---|
| ridge(Stage A emb) | n/a | 0.642 [0.571, 0.720] | 35.0 [29.8, 41.1] | 0.934 [0.897, 0.966] | 87.6 | 85.8 | n/a | n/a |
| odf_f | 37.8 | 0.671 [0.563, 0.761] | 35.6 [30.0, 42.3] | 0.915 [0.872, 0.952] | 79.8 | 87.6 | 0.09 | 0.853 |
| odf_zs | 37.9 | 0.663 [0.555, 0.756] | 34.8 [29.0, 41.9] | 0.908 [0.860, 0.952] | 76.4 | 88.8 | 0.21 | 0.840 |
| odf_f_l1 | 37.1 | 0.677 [0.563, 0.759] | 35.4 [30.6, 41.0] | 0.900 [0.851, 0.945] | 77.5 | 86.7 | nan | 0.900 |
| odf_f_vam | 39.1 | 0.685 [0.589, 0.762] | 34.8 [29.5, 41.1] | 0.920 [0.880, 0.954] | 80.9 | 86.3 | 0.23 | 0.878 |
| odf_unet_l1 | 37.8 | 0.545 [0.442, 0.654] | 37.2 [31.6, 43.6] | 0.883 [0.835, 0.929] | 75.3 | 84.5 | nan | 0.883 |
| odf_ebr | 36.0 | 0.704 [0.607, 0.784] | 32.3 [27.4, 38.1] | 0.920 [0.880, 0.953] | 74.2 | 92.2 | nan | 0.920 |
| odf_ebrx | 36.3 | 0.681 [0.566, 0.794] | 33.5 [28.3, 40.2] | 0.908 [0.860, 0.949] | 77.5 | 88.8 | 0.26 | 0.875 |
| odf_ebrtok | 35.8 | 0.720 [0.619, 0.803] | 33.3 [28.5, 39.1] | 0.904 [0.850, 0.952] | 76.4 | 87.0 | 0.22 | 0.822 |
| odf_ebrtok_zs | 35.8 | 0.697 [0.592, 0.785] | 33.3 [28.0, 39.6] | 0.917 [0.875, 0.953] | 82.0 | 87.3 | 0.16 | 0.911 |
| ridge(Stage A emb + odf_f CST) | n/a | 0.682 [0.601, 0.762] | 34.4 [29.2, 40.2] | 0.937 [0.901, 0.968] | 86.5 | 88.1 | n/a | n/a |
| ridge(Stage A emb + odf_f_vam CST) | n/a | 0.688 [0.607, 0.760] | 33.9 [29.1, 40.2] | 0.940 [0.906, 0.968] | 87.6 | 86.6 | n/a | n/a |
| ridge(Stage A emb + odf_ebrtok CST) | n/a | 0.741 [0.663, 0.805] | 31.3 [26.5, 36.9] | 0.940 [0.902, 0.973] | 88.8 | 89.1 | n/a | n/a |

Paired differences (patient-cluster bootstrap, 1000): r, MAE (negative = better), AUROC
- odf_f vs ridge(Stage A emb): r +0.029 [-0.043, +0.096] | MAE +0.6 [-3.8, +5.0] | AUROC -0.019 [-0.055, +0.010]
- odf_f vs odf_zs: r +0.008 [-0.031, +0.048] | MAE +0.9 [-2.0, +3.5] | AUROC +0.007 [-0.010, +0.026]
- odf_f vs odf_f_l1: r -0.007 [-0.062, +0.051] | MAE +0.2 [-3.6, +3.8] | AUROC +0.015 [-0.015, +0.046]
- odf_f vs odf_f_vam: r -0.015 [-0.070, +0.039] | MAE +0.9 [-2.9, +4.7] | AUROC -0.005 [-0.035, +0.027]
- odf_f vs odf_unet_l1: r +0.125 [+0.048, +0.202] | MAE -1.5 [-6.2, +2.8] | AUROC +0.031 [-0.008, +0.072]
- odf_f vs odf_ebr: r -0.033 [-0.106, +0.039] | MAE +3.4 [-1.6, +8.1] | AUROC -0.005 [-0.041, +0.026]
- odf_f vs odf_ebrx: r -0.011 [-0.069, +0.044] | MAE +2.1 [-0.7, +5.2] | AUROC +0.007 [-0.031, +0.046]
- odf_f vs odf_ebrtok: r -0.049 [-0.100, +0.003] | MAE +2.3 [-0.9, +5.8] | AUROC +0.011 [-0.023, +0.048]
- odf_f vs odf_ebrtok_zs: r -0.027 [-0.076, +0.019] | MAE +2.4 [-1.1, +5.8] | AUROC -0.003 [-0.030, +0.025]
- odf_zs vs ridge(Stage A emb): r +0.021 [-0.053, +0.092] | MAE -0.3 [-4.9, +4.6] | AUROC -0.026 [-0.065, +0.004]
- odf_zs vs odf_f: r -0.008 [-0.048, +0.031] | MAE -0.9 [-3.5, +2.0] | AUROC -0.007 [-0.026, +0.010]
- odf_zs vs odf_f_l1: r -0.015 [-0.068, +0.046] | MAE -0.6 [-3.6, +2.3] | AUROC +0.008 [-0.023, +0.039]
- odf_zs vs odf_f_vam: r -0.022 [-0.073, +0.034] | MAE -0.0 [-4.0, +3.9] | AUROC -0.012 [-0.050, +0.027]
- odf_zs vs odf_unet_l1: r +0.117 [+0.048, +0.187] | MAE -2.4 [-6.6, +1.4] | AUROC +0.024 [-0.016, +0.062]
- odf_zs vs odf_ebr: r -0.041 [-0.111, +0.026] | MAE +2.5 [-1.7, +7.1] | AUROC -0.012 [-0.051, +0.020]
- odf_zs vs odf_ebrx: r -0.019 [-0.074, +0.035] | MAE +1.3 [-1.8, +4.4] | AUROC -0.000 [-0.043, +0.039]
- odf_zs vs odf_ebrtok: r -0.057 [-0.107, -0.003] | MAE +1.5 [-1.5, +4.5] | AUROC +0.004 [-0.035, +0.041]
- odf_zs vs odf_ebrtok_zs: r -0.035 [-0.089, +0.015] | MAE +1.5 [-1.7, +4.8] | AUROC -0.010 [-0.040, +0.020]
- odf_f_l1 vs ridge(Stage A emb): r +0.036 [-0.048, +0.098] | MAE +0.4 [-3.9, +4.7] | AUROC -0.034 [-0.081, +0.006]
- odf_f_l1 vs odf_f: r +0.007 [-0.051, +0.062] | MAE -0.2 [-3.8, +3.6] | AUROC -0.015 [-0.046, +0.015]
- odf_f_l1 vs odf_zs: r +0.015 [-0.046, +0.068] | MAE +0.6 [-2.3, +3.6] | AUROC -0.008 [-0.039, +0.023]
- odf_f_l1 vs odf_f_vam: r -0.008 [-0.064, +0.046] | MAE +0.6 [-3.1, +4.3] | AUROC -0.020 [-0.047, +0.006]
- odf_f_l1 vs odf_unet_l1: r +0.132 [+0.036, +0.222] | MAE -1.7 [-6.3, +2.4] | AUROC +0.016 [-0.019, +0.053]
- odf_f_l1 vs odf_ebr: r -0.027 [-0.098, +0.040] | MAE +3.1 [-1.2, +7.3] | AUROC -0.020 [-0.062, +0.015]
- odf_f_l1 vs odf_ebrx: r -0.004 [-0.083, +0.072] | MAE +1.9 [-2.4, +6.0] | AUROC -0.008 [-0.051, +0.031]
- odf_f_l1 vs odf_ebrtok: r -0.042 [-0.096, +0.013] | MAE +2.1 [-1.3, +5.5] | AUROC -0.004 [-0.047, +0.044]
- odf_f_l1 vs odf_ebrtok_zs: r -0.020 [-0.092, +0.050] | MAE +2.2 [-2.2, +6.3] | AUROC -0.018 [-0.058, +0.025]
- odf_f_vam vs ridge(Stage A emb): r +0.044 [-0.023, +0.108] | MAE -0.2 [-4.8, +3.9] | AUROC -0.014 [-0.060, +0.027]
- odf_f_vam vs odf_f: r +0.015 [-0.039, +0.070] | MAE -0.9 [-4.7, +2.9] | AUROC +0.005 [-0.027, +0.035]
- odf_f_vam vs odf_zs: r +0.022 [-0.034, +0.073] | MAE +0.0 [-3.9, +4.0] | AUROC +0.012 [-0.027, +0.050]
- odf_f_vam vs odf_f_l1: r +0.008 [-0.046, +0.064] | MAE -0.6 [-4.3, +3.1] | AUROC +0.020 [-0.006, +0.047]
- odf_f_vam vs odf_unet_l1: r +0.140 [+0.060, +0.222] | MAE -2.4 [-7.1, +2.1] | AUROC +0.037 [-0.005, +0.082]
- odf_f_vam vs odf_ebr: r -0.019 [-0.086, +0.044] | MAE +2.5 [-2.0, +6.7] | AUROC +0.000 [-0.040, +0.036]
- odf_f_vam vs odf_ebrx: r +0.004 [-0.070, +0.084] | MAE +1.3 [-3.6, +5.8] | AUROC +0.012 [-0.035, +0.057]
- odf_f_vam vs odf_ebrtok: r -0.035 [-0.086, +0.016] | MAE +1.5 [-2.5, +5.5] | AUROC +0.016 [-0.033, +0.069]
- odf_f_vam vs odf_ebrtok_zs: r -0.012 [-0.073, +0.045] | MAE +1.5 [-3.1, +6.0] | AUROC +0.003 [-0.041, +0.045]
- odf_unet_l1 vs ridge(Stage A emb): r -0.096 [-0.183, -0.015] | MAE +2.1 [-1.7, +6.1] | AUROC -0.051 [-0.098, -0.010]
- odf_unet_l1 vs odf_f: r -0.125 [-0.202, -0.048] | MAE +1.5 [-2.8, +6.2] | AUROC -0.031 [-0.072, +0.008]
- odf_unet_l1 vs odf_zs: r -0.117 [-0.187, -0.048] | MAE +2.4 [-1.4, +6.6] | AUROC -0.024 [-0.062, +0.016]
- odf_unet_l1 vs odf_f_l1: r -0.132 [-0.222, -0.036] | MAE +1.7 [-2.4, +6.3] | AUROC -0.016 [-0.053, +0.019]
- odf_unet_l1 vs odf_f_vam: r -0.140 [-0.222, -0.060] | MAE +2.4 [-2.1, +7.1] | AUROC -0.037 [-0.082, +0.005]
- odf_unet_l1 vs odf_ebr: r -0.159 [-0.234, -0.082] | MAE +4.9 [+1.5, +8.4] | AUROC -0.036 [-0.076, -0.002]
- odf_unet_l1 vs odf_ebrx: r -0.136 [-0.202, -0.069] | MAE +3.7 [+0.2, +7.6] | AUROC -0.025 [-0.069, +0.014]
- odf_unet_l1 vs odf_ebrtok: r -0.175 [-0.239, -0.101] | MAE +3.8 [+0.4, +7.6] | AUROC -0.020 [-0.069, +0.027]
- odf_unet_l1 vs odf_ebrtok_zs: r -0.152 [-0.215, -0.082] | MAE +3.9 [+0.8, +7.3] | AUROC -0.034 [-0.076, +0.008]
- odf_ebr vs ridge(Stage A emb): r +0.062 [-0.011, +0.127] | MAE -2.8 [-6.9, +1.0] | AUROC -0.014 [-0.045, +0.013]
- odf_ebr vs odf_f: r +0.033 [-0.039, +0.106] | MAE -3.4 [-8.1, +1.6] | AUROC +0.005 [-0.026, +0.041]
- odf_ebr vs odf_zs: r +0.041 [-0.026, +0.111] | MAE -2.5 [-7.1, +1.7] | AUROC +0.012 [-0.020, +0.051]
- odf_ebr vs odf_f_l1: r +0.027 [-0.040, +0.098] | MAE -3.1 [-7.3, +1.2] | AUROC +0.020 [-0.015, +0.062]
- odf_ebr vs odf_f_vam: r +0.019 [-0.044, +0.086] | MAE -2.5 [-6.7, +2.0] | AUROC -0.000 [-0.036, +0.040]
- odf_ebr vs odf_unet_l1: r +0.159 [+0.082, +0.234] | MAE -4.9 [-8.4, -1.5] | AUROC +0.036 [+0.002, +0.076]
- odf_ebr vs odf_ebrx: r +0.023 [-0.046, +0.087] | MAE -1.2 [-5.1, +2.6] | AUROC +0.012 [-0.014, +0.037]
- odf_ebr vs odf_ebrtok: r -0.016 [-0.074, +0.041] | MAE -1.0 [-4.3, +2.5] | AUROC +0.016 [-0.019, +0.057]
- odf_ebr vs odf_ebrtok_zs: r +0.007 [-0.057, +0.075] | MAE -1.0 [-4.5, +2.5] | AUROC +0.002 [-0.027, +0.036]
- odf_ebrx vs ridge(Stage A emb): r +0.040 [-0.046, +0.122] | MAE -1.5 [-6.1, +3.1] | AUROC -0.026 [-0.060, +0.008]
- odf_ebrx vs odf_f: r +0.011 [-0.044, +0.069] | MAE -2.1 [-5.2, +0.7] | AUROC -0.007 [-0.046, +0.031]
- odf_ebrx vs odf_zs: r +0.019 [-0.035, +0.074] | MAE -1.3 [-4.4, +1.8] | AUROC +0.000 [-0.039, +0.043]
- odf_ebrx vs odf_f_l1: r +0.004 [-0.072, +0.083] | MAE -1.9 [-6.0, +2.4] | AUROC +0.008 [-0.031, +0.051]
- odf_ebrx vs odf_f_vam: r -0.004 [-0.084, +0.070] | MAE -1.3 [-5.8, +3.6] | AUROC -0.012 [-0.057, +0.035]
- odf_ebrx vs odf_unet_l1: r +0.136 [+0.069, +0.202] | MAE -3.7 [-7.6, -0.2] | AUROC +0.025 [-0.014, +0.069]
- odf_ebrx vs odf_ebr: r -0.023 [-0.087, +0.046] | MAE +1.2 [-2.6, +5.1] | AUROC -0.012 [-0.037, +0.014]
- odf_ebrx vs odf_ebrtok: r -0.038 [-0.091, +0.017] | MAE +0.2 [-2.2, +2.9] | AUROC +0.004 [-0.028, +0.042]
- odf_ebrx vs odf_ebrtok_zs: r -0.016 [-0.068, +0.046] | MAE +0.2 [-2.3, +2.5] | AUROC -0.009 [-0.043, +0.026]
- odf_ebrtok vs ridge(Stage A emb): r +0.078 [+0.002, +0.138] | MAE -1.7 [-5.7, +2.3] | AUROC -0.031 [-0.077, +0.013]
- odf_ebrtok vs odf_f: r +0.049 [-0.003, +0.100] | MAE -2.3 [-5.8, +0.9] | AUROC -0.011 [-0.048, +0.023]
- odf_ebrtok vs odf_zs: r +0.057 [+0.003, +0.107] | MAE -1.5 [-4.5, +1.5] | AUROC -0.004 [-0.041, +0.035]
- odf_ebrtok vs odf_f_l1: r +0.042 [-0.013, +0.096] | MAE -2.1 [-5.5, +1.3] | AUROC +0.004 [-0.044, +0.047]
- odf_ebrtok vs odf_f_vam: r +0.035 [-0.016, +0.086] | MAE -1.5 [-5.5, +2.5] | AUROC -0.016 [-0.069, +0.033]
- odf_ebrtok vs odf_unet_l1: r +0.175 [+0.101, +0.239] | MAE -3.8 [-7.6, -0.4] | AUROC +0.020 [-0.027, +0.069]
- odf_ebrtok vs odf_ebr: r +0.016 [-0.041, +0.074] | MAE +1.0 [-2.5, +4.3] | AUROC -0.016 [-0.057, +0.019]
- odf_ebrtok vs odf_ebrx: r +0.038 [-0.017, +0.091] | MAE -0.2 [-2.9, +2.2] | AUROC -0.004 [-0.042, +0.028]
- odf_ebrtok vs odf_ebrtok_zs: r +0.023 [-0.020, +0.061] | MAE +0.1 [-2.5, +2.3] | AUROC -0.014 [-0.046, +0.018]
- odf_ebrtok_zs vs ridge(Stage A emb): r +0.056 [-0.020, +0.124] | MAE -1.8 [-6.2, +2.6] | AUROC -0.017 [-0.053, +0.010]
- odf_ebrtok_zs vs odf_f: r +0.027 [-0.019, +0.076] | MAE -2.4 [-5.8, +1.1] | AUROC +0.003 [-0.025, +0.030]
- odf_ebrtok_zs vs odf_zs: r +0.035 [-0.015, +0.089] | MAE -1.5 [-4.8, +1.7] | AUROC +0.010 [-0.020, +0.040]
- odf_ebrtok_zs vs odf_f_l1: r +0.020 [-0.050, +0.092] | MAE -2.2 [-6.3, +2.2] | AUROC +0.018 [-0.025, +0.058]
- odf_ebrtok_zs vs odf_f_vam: r +0.012 [-0.045, +0.073] | MAE -1.5 [-6.0, +3.1] | AUROC -0.003 [-0.045, +0.041]
- odf_ebrtok_zs vs odf_unet_l1: r +0.152 [+0.082, +0.215] | MAE -3.9 [-7.3, -0.8] | AUROC +0.034 [-0.008, +0.076]
- odf_ebrtok_zs vs odf_ebr: r -0.007 [-0.075, +0.057] | MAE +1.0 [-2.5, +4.5] | AUROC -0.002 [-0.036, +0.027]
- odf_ebrtok_zs vs odf_ebrx: r +0.016 [-0.046, +0.068] | MAE -0.2 [-2.5, +2.3] | AUROC +0.009 [-0.026, +0.043]
- odf_ebrtok_zs vs odf_ebrtok: r -0.023 [-0.061, +0.020] | MAE -0.1 [-2.3, +2.5] | AUROC +0.014 [-0.018, +0.046]
- ridge(Stage A emb + odf_f CST) vs ridge(Stage A emb): r +0.041 [+0.012, +0.070] | MAE -0.6 [-2.5, +1.1] | AUROC +0.002 [-0.010, +0.019]
- ridge(Stage A emb + odf_f CST) vs odf_f: r +0.012 [-0.035, +0.064] | MAE -1.2 [-4.8, +2.1] | AUROC +0.022 [-0.008, +0.058]
- ridge(Stage A emb + odf_f CST) vs odf_ebr: r -0.022 [-0.085, +0.049] | MAE +2.2 [-2.1, +6.2] | AUROC +0.017 [-0.010, +0.048]
- ridge(Stage A emb + odf_f_vam CST) vs ridge(Stage A emb): r +0.046 [+0.006, +0.075] | MAE -1.1 [-3.2, +1.2] | AUROC +0.006 [-0.006, +0.017]
- ridge(Stage A emb + odf_f_vam CST) vs odf_f_vam: r +0.002 [-0.042, +0.045] | MAE -0.8 [-4.3, +3.0] | AUROC +0.020 [-0.015, +0.061]
- ridge(Stage A emb + odf_f_vam CST) vs odf_ebr: r -0.016 [-0.081, +0.049] | MAE +1.7 [-2.1, +5.5] | AUROC +0.021 [-0.008, +0.052]
- ridge(Stage A emb + odf_ebrtok CST) vs ridge(Stage A emb): r +0.099 [+0.063, +0.131] | MAE -3.7 [-5.9, -1.7] | AUROC +0.006 [-0.007, +0.019]
- ridge(Stage A emb + odf_ebrtok CST) vs odf_ebr: r +0.037 [-0.015, +0.092] | MAE -1.0 [-4.4, +2.5] | AUROC +0.020 [-0.008, +0.050]
- ridge(Stage A emb + odf_ebrtok CST) vs odf_ebrtok: r +0.021 [-0.022, +0.070] | MAE -2.0 [-5.1, +1.2] | AUROC +0.036 [-0.002, +0.078]

## OCT biomarkers from the fundus (185 labelled TREX DME volumes, out-of-fold)

| Model | Disruption of  | IR hemorrhages | IR HRF | Partially atta | Fully attached | Preretinal tis | Vitreous debri | DRT/ME | Fluid (IRF) | mean (B-scan) | mean (volume) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| odf_f | 0.66 | 0.80 | 0.66 | 0.53 | 0.51 | 0.55 | 0.53 | 0.84 | 0.78 | 0.651 | 0.650 |
| odf_zs | 0.60 | 0.79 | 0.69 | 0.54 | 0.49 | 0.51 | 0.56 | 0.85 | 0.79 | 0.647 | 0.653 |
| odf_f_l1 | 0.57 | 0.75 | 0.43 | 0.52 | 0.43 | 0.48 | 0.50 | 0.71 | 0.59 | 0.552 | 0.564 |
| odf_f_vam | 0.62 | 0.81 | 0.69 | 0.48 | 0.54 | 0.57 | 0.57 | 0.83 | 0.79 | 0.655 | 0.666 |
| odf_unet_l1 | 0.52 | 0.76 | 0.69 | 0.44 | 0.48 | 0.53 | 0.51 | 0.42 | 0.51 | 0.540 | 0.533 |
| odf_ebr | 0.52 | 0.71 | 0.68 | 0.52 | 0.51 | 0.49 | 0.53 | 0.80 | 0.77 | 0.614 | 0.585 |
| odf_ebrx | 0.74 | 0.75 | 0.71 | 0.52 | 0.50 | 0.65 | 0.55 | 0.88 | 0.84 | 0.682 | 0.649 |
| odf_ebrtok | 0.74 | 0.80 | 0.72 | 0.49 | 0.47 | 0.68 | 0.55 | 0.89 | 0.83 | 0.685 | 0.648 |
| odf_ebrtok_zs | 0.68 | 0.74 | 0.69 | 0.49 | 0.48 | 0.64 | 0.54 | 0.87 | 0.82 | 0.661 | 0.642 |
