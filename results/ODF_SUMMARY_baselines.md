# Stage A v8: OCT-Distilled Fundus (ODF) - fundus-only OCT thickness / DME / biomarkers on OLIVES (5 patient folds, out-of-fold)

CST read-out rule chosen on validation folds: odf_ebr: centre (val r fovea 0.684, centre 0.713); odf_ebrtok: centre (val r fovea 0.755, centre 0.759); odf_deeprt: centre (val r fovea 0.306, centre 0.435)

Clinical CST: 759 labelled visits common to all rows (87 patients); CST >= 300 um: 0.12

| Model | map MAE (um, all test visits) | CST r | CST MAE (um, calibrated) | ci-DME AUROC | sens @300 | spec @300 | SD-error rho | AUROC 80% most certain |
|---|---|---|---|---|---|---|---|---|
| ridge(Stage A emb) | n/a | 0.642 [0.571, 0.720] | 35.0 [29.8, 41.1] | 0.934 [0.897, 0.966] | 87.6 | 85.8 | n/a | n/a |
| odf_ebr | 36.0 | 0.704 [0.607, 0.784] | 32.3 [27.4, 38.1] | 0.920 [0.880, 0.953] | 74.2 | 92.2 | nan | 0.920 |
| odf_ebrtok | 35.8 | 0.720 [0.619, 0.803] | 33.3 [28.5, 39.1] | 0.904 [0.850, 0.952] | 76.4 | 87.0 | 0.22 | 0.822 |
| odf_deeprt | 44.2 | 0.426 [0.325, 0.543] | 38.9 [33.4, 45.8] | 0.824 [0.752, 0.890] | 61.8 | 84.3 | nan | 0.824 |
| ridge(Stage A emb + odf_ebrtok CST) | n/a | 0.741 [0.663, 0.805] | 31.3 [26.5, 36.9] | 0.940 [0.902, 0.973] | 88.8 | 89.1 | n/a | n/a |

Paired differences (patient-cluster bootstrap, 1000): r, MAE (negative = better), AUROC
- odf_ebr vs ridge(Stage A emb): r +0.062 [-0.011, +0.127] | MAE -2.8 [-6.9, +1.0] | AUROC -0.014 [-0.045, +0.013]
- odf_ebr vs odf_ebrtok: r -0.016 [-0.074, +0.041] | MAE -1.0 [-4.3, +2.5] | AUROC +0.016 [-0.019, +0.057]
- odf_ebr vs odf_deeprt: r +0.278 [+0.172, +0.377] | MAE -6.7 [-11.1, -2.6] | AUROC +0.095 [+0.034, +0.166]
- odf_ebrtok vs ridge(Stage A emb): r +0.078 [+0.002, +0.138] | MAE -1.7 [-5.7, +2.3] | AUROC -0.031 [-0.077, +0.013]
- odf_ebrtok vs odf_ebr: r +0.016 [-0.041, +0.074] | MAE +1.0 [-2.5, +4.3] | AUROC -0.016 [-0.057, +0.019]
- odf_ebrtok vs odf_deeprt: r +0.294 [+0.195, +0.392] | MAE -5.6 [-11.0, -1.2] | AUROC +0.079 [+0.016, +0.151]
- odf_deeprt vs ridge(Stage A emb): r -0.216 [-0.312, -0.122] | MAE +3.9 [-0.4, +8.5] | AUROC -0.110 [-0.185, -0.046]
- odf_deeprt vs odf_ebr: r -0.278 [-0.377, -0.172] | MAE +6.7 [+2.6, +11.1] | AUROC -0.095 [-0.166, -0.034]
- odf_deeprt vs odf_ebrtok: r -0.294 [-0.392, -0.195] | MAE +5.6 [+1.2, +11.0] | AUROC -0.079 [-0.151, -0.016]
- ridge(Stage A emb + odf_ebrtok CST) vs ridge(Stage A emb): r +0.099 [+0.063, +0.131] | MAE -3.7 [-5.9, -1.7] | AUROC +0.006 [-0.007, +0.019]
- ridge(Stage A emb + odf_ebrtok CST) vs odf_ebr: r +0.037 [-0.015, +0.092] | MAE -1.0 [-4.4, +2.5] | AUROC +0.020 [-0.008, +0.050]
- ridge(Stage A emb + odf_ebrtok CST) vs odf_ebrtok: r +0.021 [-0.022, +0.070] | MAE -2.0 [-5.1, +1.2] | AUROC +0.036 [-0.002, +0.078]

## OCT biomarkers from the fundus (185 labelled TREX DME volumes, out-of-fold)

| Model | Disruption of  | IR hemorrhages | IR HRF | Partially atta | Fully attached | Preretinal tis | Vitreous debri | DRT/ME | Fluid (IRF) | mean (B-scan) | mean (volume) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| odf_ebr | 0.52 | 0.71 | 0.68 | 0.52 | 0.51 | 0.49 | 0.53 | 0.80 | 0.77 | 0.614 | 0.585 |
| odf_ebrtok | 0.74 | 0.80 | 0.72 | 0.49 | 0.47 | 0.68 | 0.55 | 0.89 | 0.83 | 0.685 | 0.648 |
| odf_deeprt | 0.49 | 0.39 | 0.47 | 0.54 | 0.56 | 0.58 | 0.52 | 0.57 | 0.50 | 0.511 | 0.534 |
