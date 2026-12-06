# Stage A v8: OCT-Distilled Fundus (ODF) - fundus-only OCT thickness / DME / biomarkers on OLIVES (5 patient folds, out-of-fold)

CST read-out rule chosen on validation folds: odf_ebrtok: centre (val r fovea 0.755, centre 0.759); odf_ebrtok_zs: centre (val r fovea 0.758, centre 0.771); odf_ebrtok_rfg: centre (val r fovea 0.717, centre 0.774); odf_ebrtok_dinol: centre (val r fovea 0.711, centre 0.757)

Clinical CST: 759 labelled visits common to all rows (87 patients); CST >= 300 um: 0.12

| Model | map MAE (um, all test visits) | CST r | CST MAE (um, calibrated) | ci-DME AUROC | sens @300 | spec @300 | SD-error rho | AUROC 80% most certain |
|---|---|---|---|---|---|---|---|---|
| ridge(Stage A emb) | n/a | 0.642 [0.571, 0.720] | 35.0 [29.8, 41.1] | 0.934 [0.897, 0.966] | 87.6 | 85.8 | n/a | n/a |
| odf_ebrtok | 35.8 | 0.720 [0.619, 0.803] | 33.3 [28.5, 39.1] | 0.904 [0.850, 0.952] | 76.4 | 87.0 | 0.22 | 0.822 |
| odf_ebrtok_zs | 35.8 | 0.697 [0.592, 0.785] | 33.3 [28.0, 39.6] | 0.917 [0.875, 0.953] | 82.0 | 87.3 | 0.16 | 0.911 |
| odf_ebrtok_rfg | 35.3 | 0.710 [0.605, 0.790] | 34.2 [29.3, 39.7] | 0.916 [0.873, 0.952] | 74.2 | 88.5 | 0.21 | 0.887 |
| odf_ebrtok_dinol | 35.1 | 0.700 [0.598, 0.790] | 34.0 [28.9, 40.7] | 0.909 [0.869, 0.948] | 77.5 | 88.1 | 0.19 | 0.823 |
| ridge(Stage A emb + odf_ebrtok CST) | n/a | 0.741 [0.663, 0.805] | 31.3 [26.5, 36.9] | 0.940 [0.902, 0.973] | 88.8 | 89.1 | n/a | n/a |

Paired differences (patient-cluster bootstrap, 1000): r, MAE (negative = better), AUROC
- odf_ebrtok vs ridge(Stage A emb): r +0.078 [+0.002, +0.138] | MAE -1.7 [-5.7, +2.3] | AUROC -0.031 [-0.077, +0.013]
- odf_ebrtok vs odf_ebrtok_zs: r +0.023 [-0.020, +0.061] | MAE +0.1 [-2.5, +2.3] | AUROC -0.014 [-0.046, +0.018]
- odf_ebrtok vs odf_ebrtok_rfg: r +0.010 [-0.036, +0.057] | MAE -0.9 [-4.4, +2.2] | AUROC -0.012 [-0.041, +0.017]
- odf_ebrtok vs odf_ebrtok_dinol: r +0.020 [-0.018, +0.054] | MAE -0.7 [-3.3, +1.8] | AUROC -0.006 [-0.037, +0.024]
- odf_ebrtok_zs vs ridge(Stage A emb): r +0.056 [-0.020, +0.124] | MAE -1.8 [-6.2, +2.6] | AUROC -0.017 [-0.053, +0.010]
- odf_ebrtok_zs vs odf_ebrtok: r -0.023 [-0.061, +0.020] | MAE -0.1 [-2.3, +2.5] | AUROC +0.014 [-0.018, +0.046]
- odf_ebrtok_zs vs odf_ebrtok_rfg: r -0.013 [-0.065, +0.039] | MAE -0.9 [-4.0, +2.4] | AUROC +0.002 [-0.020, +0.021]
- odf_ebrtok_zs vs odf_ebrtok_dinol: r -0.003 [-0.053, +0.043] | MAE -0.8 [-3.4, +2.1] | AUROC +0.008 [-0.025, +0.040]
- odf_ebrtok_rfg vs ridge(Stage A emb): r +0.068 [-0.013, +0.131] | MAE -0.9 [-5.0, +3.6] | AUROC -0.018 [-0.059, +0.017]
- odf_ebrtok_rfg vs odf_ebrtok: r -0.010 [-0.057, +0.036] | MAE +0.9 [-2.2, +4.4] | AUROC +0.012 [-0.017, +0.041]
- odf_ebrtok_rfg vs odf_ebrtok_zs: r +0.013 [-0.039, +0.065] | MAE +0.9 [-2.4, +4.0] | AUROC -0.002 [-0.021, +0.020]
- odf_ebrtok_rfg vs odf_ebrtok_dinol: r +0.010 [-0.052, +0.071] | MAE +0.1 [-3.7, +4.0] | AUROC +0.006 [-0.022, +0.033]
- odf_ebrtok_dinol vs ridge(Stage A emb): r +0.058 [-0.021, +0.127] | MAE -1.0 [-5.3, +3.6] | AUROC -0.025 [-0.062, +0.015]
- odf_ebrtok_dinol vs odf_ebrtok: r -0.020 [-0.054, +0.018] | MAE +0.7 [-1.8, +3.3] | AUROC +0.006 [-0.024, +0.037]
- odf_ebrtok_dinol vs odf_ebrtok_zs: r +0.003 [-0.043, +0.053] | MAE +0.8 [-2.1, +3.4] | AUROC -0.008 [-0.040, +0.025]
- odf_ebrtok_dinol vs odf_ebrtok_rfg: r -0.010 [-0.071, +0.052] | MAE -0.1 [-4.0, +3.7] | AUROC -0.006 [-0.033, +0.022]
- ridge(Stage A emb + odf_ebrtok CST) vs ridge(Stage A emb): r +0.099 [+0.063, +0.131] | MAE -3.7 [-5.9, -1.7] | AUROC +0.006 [-0.007, +0.019]
- ridge(Stage A emb + odf_ebrtok CST) vs odf_ebrtok: r +0.021 [-0.022, +0.070] | MAE -2.0 [-5.1, +1.2] | AUROC +0.036 [-0.002, +0.078]

## OCT biomarkers from the fundus (185 labelled TREX DME volumes, out-of-fold)

| Model | Disruption of  | IR hemorrhages | IR HRF | Partially atta | Fully attached | Preretinal tis | Vitreous debri | DRT/ME | Fluid (IRF) | mean (B-scan) | mean (volume) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| odf_ebrtok | 0.74 | 0.80 | 0.72 | 0.49 | 0.47 | 0.68 | 0.55 | 0.89 | 0.83 | 0.685 | 0.648 |
| odf_ebrtok_zs | 0.68 | 0.74 | 0.69 | 0.49 | 0.48 | 0.64 | 0.54 | 0.87 | 0.82 | 0.661 | 0.642 |
| odf_ebrtok_rfg | 0.68 | 0.80 | 0.70 | 0.54 | 0.48 | 0.59 | 0.54 | 0.88 | 0.82 | 0.670 | 0.650 |
| odf_ebrtok_dinol | 0.67 | 0.77 | 0.72 | 0.48 | 0.46 | 0.65 | 0.51 | 0.89 | 0.83 | 0.665 | 0.634 |
