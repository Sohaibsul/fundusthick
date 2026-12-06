# Stage A v8: OCT-Distilled Fundus (ODF) - fundus-only OCT thickness / DME / biomarkers on OLIVES (5 patient folds, out-of-fold)

CST read-out rule chosen on validation folds: odf_ebr: centre (val r fovea 0.684, centre 0.713); odf_ebrtok: centre (val r fovea 0.755, centre 0.759); odf_ebrtok_zs: centre (val r fovea 0.758, centre 0.771); odf_ebrtok_ml: centre (val r fovea 0.731, centre 0.758)

Clinical CST: 759 labelled visits common to all rows (87 patients); CST >= 300 um: 0.12

| Model | map MAE (um, all test visits) | CST r | CST MAE (um, calibrated) | ci-DME AUROC | sens @300 | spec @300 | SD-error rho | AUROC 80% most certain |
|---|---|---|---|---|---|---|---|---|
| ridge(Stage A emb) | n/a | 0.642 [0.571, 0.720] | 35.0 [29.8, 41.1] | 0.934 [0.897, 0.966] | 87.6 | 85.8 | n/a | n/a |
| odf_ebr | 36.0 | 0.704 [0.607, 0.784] | 32.3 [27.4, 38.1] | 0.920 [0.880, 0.953] | 74.2 | 92.2 | nan | 0.920 |
| odf_ebrtok | 35.8 | 0.720 [0.619, 0.803] | 33.3 [28.5, 39.1] | 0.904 [0.850, 0.952] | 76.4 | 87.0 | 0.22 | 0.822 |
| odf_ebrtok_zs | 35.8 | 0.697 [0.592, 0.785] | 33.3 [28.0, 39.6] | 0.917 [0.875, 0.953] | 82.0 | 87.3 | 0.16 | 0.911 |
| odf_ebrtok_ml | 36.0 | 0.715 [0.617, 0.788] | 32.4 [27.4, 38.8] | 0.908 [0.855, 0.951] | 84.3 | 86.0 | 0.24 | 0.891 |
| ridge(Stage A emb + odf_ebrtok CST) | n/a | 0.741 [0.663, 0.805] | 31.3 [26.5, 36.9] | 0.940 [0.902, 0.973] | 88.8 | 89.1 | n/a | n/a |

Paired differences (patient-cluster bootstrap, 1000): r, MAE (negative = better), AUROC
- odf_ebr vs ridge(Stage A emb): r +0.062 [-0.011, +0.127] | MAE -2.8 [-6.9, +1.0] | AUROC -0.014 [-0.045, +0.013]
- odf_ebr vs odf_ebrtok: r -0.016 [-0.074, +0.041] | MAE -1.0 [-4.3, +2.5] | AUROC +0.016 [-0.019, +0.057]
- odf_ebr vs odf_ebrtok_zs: r +0.007 [-0.057, +0.075] | MAE -1.0 [-4.5, +2.5] | AUROC +0.002 [-0.027, +0.036]
- odf_ebr vs odf_ebrtok_ml: r -0.011 [-0.066, +0.053] | MAE -0.1 [-3.5, +3.5] | AUROC +0.012 [-0.022, +0.049]
- odf_ebrtok vs ridge(Stage A emb): r +0.078 [+0.002, +0.138] | MAE -1.7 [-5.7, +2.3] | AUROC -0.031 [-0.077, +0.013]
- odf_ebrtok vs odf_ebr: r +0.016 [-0.041, +0.074] | MAE +1.0 [-2.5, +4.3] | AUROC -0.016 [-0.057, +0.019]
- odf_ebrtok vs odf_ebrtok_zs: r +0.023 [-0.020, +0.061] | MAE +0.1 [-2.5, +2.3] | AUROC -0.014 [-0.046, +0.018]
- odf_ebrtok vs odf_ebrtok_ml: r +0.005 [-0.042, +0.050] | MAE +0.9 [-1.7, +3.3] | AUROC -0.004 [-0.044, +0.035]
- odf_ebrtok_zs vs ridge(Stage A emb): r +0.056 [-0.020, +0.124] | MAE -1.8 [-6.2, +2.6] | AUROC -0.017 [-0.053, +0.010]
- odf_ebrtok_zs vs odf_ebr: r -0.007 [-0.075, +0.057] | MAE +1.0 [-2.5, +4.5] | AUROC -0.002 [-0.036, +0.027]
- odf_ebrtok_zs vs odf_ebrtok: r -0.023 [-0.061, +0.020] | MAE -0.1 [-2.3, +2.5] | AUROC +0.014 [-0.018, +0.046]
- odf_ebrtok_zs vs odf_ebrtok_ml: r -0.018 [-0.049, +0.013] | MAE +0.9 [-1.0, +2.9] | AUROC +0.009 [-0.015, +0.040]
- odf_ebrtok_ml vs ridge(Stage A emb): r +0.073 [+0.004, +0.132] | MAE -2.6 [-7.0, +1.4] | AUROC -0.026 [-0.071, +0.008]
- odf_ebrtok_ml vs odf_ebr: r +0.011 [-0.053, +0.066] | MAE +0.1 [-3.5, +3.5] | AUROC -0.012 [-0.049, +0.022]
- odf_ebrtok_ml vs odf_ebrtok: r -0.005 [-0.050, +0.042] | MAE -0.9 [-3.3, +1.7] | AUROC +0.004 [-0.035, +0.044]
- odf_ebrtok_ml vs odf_ebrtok_zs: r +0.018 [-0.013, +0.049] | MAE -0.9 [-2.9, +1.0] | AUROC -0.009 [-0.040, +0.015]
- ridge(Stage A emb + odf_ebrtok CST) vs ridge(Stage A emb): r +0.099 [+0.063, +0.131] | MAE -3.7 [-5.9, -1.7] | AUROC +0.006 [-0.007, +0.019]
- ridge(Stage A emb + odf_ebrtok CST) vs odf_ebr: r +0.037 [-0.015, +0.092] | MAE -1.0 [-4.4, +2.5] | AUROC +0.020 [-0.008, +0.050]
- ridge(Stage A emb + odf_ebrtok CST) vs odf_ebrtok: r +0.021 [-0.022, +0.070] | MAE -2.0 [-5.1, +1.2] | AUROC +0.036 [-0.002, +0.078]

## OCT biomarkers from the fundus (185 labelled TREX DME volumes, out-of-fold)

| Model | Disruption of  | IR hemorrhages | IR HRF | Partially atta | Fully attached | Preretinal tis | Vitreous debri | DRT/ME | Fluid (IRF) | mean (B-scan) | mean (volume) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| odf_ebr | 0.52 | 0.71 | 0.68 | 0.52 | 0.51 | 0.49 | 0.53 | 0.80 | 0.77 | 0.614 | 0.585 |
| odf_ebrtok | 0.74 | 0.80 | 0.72 | 0.49 | 0.47 | 0.68 | 0.55 | 0.89 | 0.83 | 0.685 | 0.648 |
| odf_ebrtok_zs | 0.68 | 0.74 | 0.69 | 0.49 | 0.48 | 0.64 | 0.54 | 0.87 | 0.82 | 0.661 | 0.642 |
| odf_ebrtok_ml | 0.70 | 0.74 | 0.69 | 0.51 | 0.48 | 0.63 | 0.55 | 0.87 | 0.82 | 0.665 | 0.625 |
