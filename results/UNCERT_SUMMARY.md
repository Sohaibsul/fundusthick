# Stage A Amendment 24: does the ensemble uncertainty flag unreliable visits? (analysis only)

759 labelled visits, ens5 members. Spearman rho(U, |CST error|) = **0.180** [95% CI 0.023, 0.340]

| Visits kept (most certain) | n | CST r [95% CI] | CST MAE (um) | ci-DME AUROC [95% CI] | Sens / Spec (%) |
|---|---|---|---|---|---|
| 100% | 759 | 0.740 [0.645, 0.818] | 31.2 | 0.936 [0.902, 0.966] | 77.5 / 90.7 |
| 90% | 683 | 0.425 [0.245, 0.581] | 25.0 | 0.908 [0.854, 0.949] | 60.0 / 93.5 |
| 80% | 607 | 0.338 [0.091, 0.528] | 23.8 | 0.917 [0.856, 0.970] | 58.3 / 95.4 |
| 70% | 531 | 0.286 [0.037, 0.531] | 23.9 | 0.914 [0.832, 0.974] | 55.0 / 95.1 |

As a referral system (uncertain visits go to OCT, which finds their DME):

| Visits kept | Referred | DME among referred | System ci-DME sensitivity | Missed DME | Specificity among kept |
|---|---|---|---|---|---|
| 100% | 0 | – | 77.5% | 20 | 90.7% |
| 90% | 76 | 49 (64% vs 12% overall) | 82.0% | 16 | 93.5% |
| 80% | 152 | 65 (43% vs 12% overall) | 88.8% | 10 | 95.4% |
| 70% | 228 | 69 (30% vs 12% overall) | 89.9% | 9 | 95.1% |
