# Stage A v8: OCT-Distilled Fundus (ODF) - fundus-only OCT thickness / DME / biomarkers on OLIVES (5 patient folds, out-of-fold)

CST read-out rule chosen on validation folds: odf_ebrtok: centre (val r fovea 0.755, centre 0.759); odf_ebrlora: centre (val r fovea 0.730, centre 0.750)

Clinical CST: 759 labelled visits common to all rows (87 patients); CST >= 300 um: 0.12

| Model | map MAE (um, all test visits) | CST r | CST MAE (um, calibrated) | ci-DME AUROC | sens @300 | spec @300 | SD-error rho | AUROC 80% most certain |
|---|---|---|---|---|---|---|---|---|
| ridge(Stage A emb) | n/a | 0.642 [0.571, 0.720] | 35.0 [29.8, 41.1] | 0.934 [0.897, 0.966] | 87.6 | 85.8 | n/a | n/a |
| odf_ebrtok | 35.8 | 0.720 [0.619, 0.803] | 33.3 [28.5, 39.1] | 0.904 [0.850, 0.952] | 76.4 | 87.0 | 0.22 | 0.822 |
| odf_ebrlora | 36.1 | 0.710 [0.611, 0.788] | 33.2 [28.1, 39.0] | 0.911 [0.862, 0.956] | 77.5 | 88.5 | 0.24 | 0.854 |
| ridge(Stage A emb + odf_ebrtok CST) | n/a | 0.741 [0.663, 0.805] | 31.3 [26.5, 36.9] | 0.940 [0.902, 0.973] | 88.8 | 89.1 | n/a | n/a |

Paired differences (patient-cluster bootstrap, 1000): r, MAE (negative = better), AUROC
- odf_ebrtok vs ridge(Stage A emb): r +0.078 [+0.002, +0.138] | MAE -1.7 [-5.7, +2.3] | AUROC -0.031 [-0.077, +0.013]
- odf_ebrtok vs odf_ebrlora: r +0.010 [-0.010, +0.028] | MAE +0.2 [-1.6, +1.8] | AUROC -0.007 [-0.019, +0.004]
- odf_ebrlora vs ridge(Stage A emb): r +0.068 [-0.004, +0.128] | MAE -1.9 [-6.0, +2.4] | AUROC -0.024 [-0.067, +0.019]
- odf_ebrlora vs odf_ebrtok: r -0.010 [-0.028, +0.010] | MAE -0.2 [-1.8, +1.6] | AUROC +0.007 [-0.004, +0.019]
- ridge(Stage A emb + odf_ebrtok CST) vs ridge(Stage A emb): r +0.099 [+0.063, +0.131] | MAE -3.7 [-5.9, -1.7] | AUROC +0.006 [-0.007, +0.019]
- ridge(Stage A emb + odf_ebrtok CST) vs odf_ebrtok: r +0.021 [-0.022, +0.070] | MAE -2.0 [-5.1, +1.2] | AUROC +0.036 [-0.002, +0.078]

## OCT biomarkers from the fundus (185 labelled TREX DME volumes, out-of-fold)

| Model | Disruption of  | IR hemorrhages | IR HRF | Partially atta | Fully attached | Preretinal tis | Vitreous debri | DRT/ME | Fluid (IRF) | mean (B-scan) | mean (volume) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| odf_ebrtok | 0.74 | 0.80 | 0.72 | 0.49 | 0.47 | 0.68 | 0.55 | 0.89 | 0.83 | 0.685 | 0.648 |
| odf_ebrlora | 0.72 | 0.79 | 0.69 | 0.53 | 0.50 | 0.64 | 0.57 | 0.88 | 0.83 | 0.683 | 0.660 |
