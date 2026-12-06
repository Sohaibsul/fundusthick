# Stage A Amendment 15: other frozen foundation models

## Validation score of each ensemble (rule)

- ens3: val r 0.7746
- ens3 + RETFound-Green: val r 0.7851
- ens3 + DINOv2-L: val r 0.7842
- ens5 (all): val r 0.7892
- **winner: ens5 (all)**

## Test (out-of-fold), 759 labelled visits

| Model | CST r [95% CI] | CST MAE (um) | ci-DME AUROC [95% CI] |
|---|---|---|---|
| ens3 | 0.735 [0.637, 0.813] | 31.0 | 0.935 [0.897, 0.967] |
| ens3 + RETFound-Green | 0.740 [0.644, 0.816] | 31.0 | 0.937 [0.902, 0.968] |
| ens3 + DINOv2-L | 0.736 [0.639, 0.817] | 31.1 | 0.935 [0.898, 0.967] |
| ens5 (all) | 0.740 [0.642, 0.817] | 31.2 | 0.936 [0.900, 0.967] |
| Hybrid+ | 0.762 [0.686, 0.828] | 29.6 | 0.941 [0.901, 0.975] |
| Hybrid+ (with ens5 (all) members) | 0.778 [0.702, 0.842] | 28.7 | 0.949 [0.917, 0.975] |

Paired differences (patient-cluster bootstrap 1000): r, MAE (negative = better), AUROC
- ens3 + RETFound-Green vs ens3: r +0.006 [-0.008, +0.018] | MAE +0.0 [-0.7, +0.8] | AUROC +0.003 [-0.003, +0.009]
- ens3 + DINOv2-L vs ens3: r +0.001 [-0.009, +0.012] | MAE +0.1 [-0.6, +0.8] | AUROC +0.000 [-0.006, +0.007]
- ens5 (all) vs ens3: r +0.005 [-0.007, +0.017] | MAE +0.2 [-0.6, +1.0] | AUROC +0.001 [-0.007, +0.009]
- Hybrid+ (with ens5 (all) members) vs Hybrid+: r +0.015 [-0.004, +0.032] | MAE -0.9 [-1.9, +0.3] | AUROC +0.008 [-0.009, +0.023]
