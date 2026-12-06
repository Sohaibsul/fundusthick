# Stage A v8: OCT-Distilled Fundus (ODF) - fundus-only OCT thickness / DME / biomarkers on OLIVES (5 patient folds, out-of-fold)

CST read-out rule chosen on validation folds: odf_ebrtok: centre (val r fovea 0.755, centre 0.759); odf_ebrtok_shuf: centre (val r fovea 0.479, centre 0.522)

Clinical CST: 759 labelled visits common to all rows (87 patients); CST >= 300 um: 0.12

| Model | map MAE (um, all test visits) | CST r | CST MAE (um, calibrated) | ci-DME AUROC | sens @300 | spec @300 | SD-error rho | AUROC 80% most certain |
|---|---|---|---|---|---|---|---|---|
| ridge(Stage A emb) | n/a | 0.642 [0.571, 0.720] | 35.0 [29.8, 41.1] | 0.934 [0.897, 0.966] | 87.6 | 85.8 | n/a | n/a |
| odf_ebrtok | 35.8 | 0.720 [0.619, 0.803] | 33.3 [28.5, 39.1] | 0.904 [0.850, 0.952] | 76.4 | 87.0 | 0.22 | 0.822 |
| odf_ebrtok_shuf | 41.0 | 0.494 [0.391, 0.587] | 38.0 [32.9, 45.2] | 0.776 [0.699, 0.857] | 58.4 | 86.4 | 0.12 | 0.666 |
| ridge(Stage A emb + odf_ebrtok CST) | n/a | 0.741 [0.663, 0.805] | 31.3 [26.5, 36.9] | 0.940 [0.902, 0.973] | 88.8 | 89.1 | n/a | n/a |

Paired differences (patient-cluster bootstrap, 1000): r, MAE (negative = better), AUROC
- odf_ebrtok vs ridge(Stage A emb): r +0.078 [+0.002, +0.138] | MAE -1.7 [-5.7, +2.3] | AUROC -0.031 [-0.077, +0.013]
- odf_ebrtok vs odf_ebrtok_shuf: r +0.226 [+0.147, +0.306] | MAE -4.7 [-9.5, -0.5] | AUROC +0.128 [+0.081, +0.175]
- odf_ebrtok_shuf vs ridge(Stage A emb): r -0.148 [-0.240, -0.068] | MAE +3.0 [-1.1, +7.3] | AUROC -0.158 [-0.231, -0.083]
- odf_ebrtok_shuf vs odf_ebrtok: r -0.226 [-0.306, -0.147] | MAE +4.7 [+0.5, +9.5] | AUROC -0.128 [-0.175, -0.081]
- ridge(Stage A emb + odf_ebrtok CST) vs ridge(Stage A emb): r +0.099 [+0.063, +0.131] | MAE -3.7 [-5.9, -1.7] | AUROC +0.006 [-0.007, +0.019]
- ridge(Stage A emb + odf_ebrtok CST) vs odf_ebrtok: r +0.021 [-0.022, +0.070] | MAE -2.0 [-5.1, +1.2] | AUROC +0.036 [-0.002, +0.078]

## OCT biomarkers from the fundus (185 labelled TREX DME volumes, out-of-fold)

| Model | Disruption of  | IR hemorrhages | IR HRF | Partially atta | Fully attached | Preretinal tis | Vitreous debri | DRT/ME | Fluid (IRF) | mean (B-scan) | mean (volume) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| odf_ebrtok | 0.74 | 0.80 | 0.72 | 0.49 | 0.47 | 0.68 | 0.55 | 0.89 | 0.83 | 0.685 | 0.648 |
| odf_ebrtok_shuf | 0.69 | 0.71 | 0.67 | 0.49 | 0.48 | 0.55 | 0.51 | 0.80 | 0.76 | 0.628 | 0.595 |
