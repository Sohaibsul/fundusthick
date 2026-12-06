# Stage A Amendment 8: no-training improvements (OOF, 5 patient folds)

759 labelled visits common to all rows

| Model | CST r | CST MAE (um) | ci-DME AUROC | sens @300 | spec @300 |
|---|---|---|---|---|---|
| odf_ebr | 0.704 [0.607, 0.784] | 32.3 | 0.920 [0.880, 0.953] | 74.2 | 92.2 |
| odf_ebrtok | 0.720 [0.619, 0.803] | 33.3 | 0.904 [0.850, 0.952] | 76.4 | 87.0 |
| odf_ebrtok_zs | 0.697 [0.592, 0.785] | 33.3 | 0.917 [0.875, 0.953] | 82.0 | 87.3 |
| ODF+ ens3 | 0.735 [0.637, 0.813] | 31.0 | 0.935 [0.897, 0.967] | 77.5 | 90.7 |
| Hybrid | 0.741 [0.663, 0.805] | 31.3 | 0.940 [0.902, 0.973] | 88.8 | 89.1 |
| Hybrid+ | 0.762 [0.686, 0.828] | 29.6 | 0.941 [0.901, 0.975] | 87.6 | 89.0 |

Paired differences (patient-cluster bootstrap 1000): r, MAE (negative = better), AUROC
- ODF+ ens3 vs odf_ebrtok: r +0.015 [-0.010, +0.042] | MAE -2.3 [-4.2, -0.5] | AUROC +0.031 [+0.007, +0.062]
- ODF+ ens3 vs odf_ebr: r +0.031 [-0.010, +0.069] | MAE -1.3 [-3.6, +0.8] | AUROC +0.015 [-0.001, +0.034]
- Hybrid+ vs Hybrid: r +0.022 [+0.004, +0.043] | MAE -1.7 [-3.5, -0.1] | AUROC +0.001 [-0.020, +0.022]
- Hybrid+ vs odf_ebr: r +0.058 [+0.010, +0.112] | MAE -2.7 [-5.8, +0.1] | AUROC +0.021 [-0.004, +0.050]
