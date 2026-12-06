# Stage A Amendment 20: seed ensembles

## Validation score (rule)

- ens5 (seed 0): val r 0.7892
- ens15 (seeds 0-2): val r 0.7931
- **winner: ens15 (seeds 0-2)**

## Test (out-of-fold), 759 labelled visits

| Model | CST r [95% CI] | CST MAE (um) | ci-DME AUROC [95% CI] |
|---|---|---|---|
| ens5 (seed 0) | 0.740 [0.642, 0.817] | 31.2 | 0.936 [0.900, 0.967] |
| ens15 (seeds 0-2) | 0.757 [0.666, 0.832] | 29.8 | 0.943 [0.910, 0.971] |
| Hybrid+ (ens5 (seed 0)) | 0.778 [0.702, 0.842] | 28.7 | 0.949 [0.917, 0.975] |
| Hybrid+ (ens15 (seeds 0-2)) | 0.791 [0.721, 0.853] | 27.8 | 0.939 [0.902, 0.969] |

Paired differences ens15 - ens5 (patient-cluster bootstrap 1000): r, MAE (negative = better), AUROC
- ens15 (seeds 0-2) vs ens5 (seed 0): r +0.018 [+0.001, +0.037] | MAE -1.3 [-2.4, -0.2] | AUROC +0.007 [-0.002, +0.020]
- Hybrid+ (ens15 (seeds 0-2)) vs Hybrid+ (ens5 (seed 0)): r +0.014 [+0.000, +0.028] | MAE -0.9 [-2.3, +0.4] | AUROC -0.010 [-0.028, +0.005]
