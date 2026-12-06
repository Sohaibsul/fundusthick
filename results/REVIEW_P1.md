# Paper 1: reviewer analyses

ci-DME: 89 visits from 53 patients (of 87 patients, 759 visits)

## Paired patient-cluster bootstrap (2000 resamples): ensemble minus comparator

| Comparator | d CST r [95% CI], p | d CST MAE [95% CI], p | d AUROC [95% CI], p |
|---|---|---|---|
| FundusThick+ | -0.034 [-0.071, -0.000], p=0.050 | +2.017 [-0.122, +4.108], p=0.063 | -0.013 [-0.031, +0.001], p=0.080 |
| FundusThick single | +0.038 [+0.016, +0.062], p=0.001 | -3.480 [-5.208, -1.423], p=0.000 | +0.039 [+0.014, +0.070], p=0.001 |
| Ebrahimi single | +0.053 [+0.007, +0.105], p=0.020 | -2.434 [-5.396, +0.152], p=0.076 | +0.023 [+0.004, +0.045], p=0.019 |
| DeepRT | +0.332 [+0.232, +0.422], p=0.000 | -9.120 [-14.520, -4.398], p=0.000 | +0.119 [+0.063, +0.182], p=0.000 |
| FundusThick multi (single) | +0.027 [-0.012, +0.071], p=0.189 | -2.580 [-4.933, -0.209], p=0.035 | +0.032 [+0.011, +0.059], p=0.001 |
| FundusThick multi+bNLL+cw (single) | +0.004 [-0.027, +0.036], p=0.785 | -1.902 [-4.194, +0.439], p=0.117 | +0.014 [-0.003, +0.036], p=0.119 |
| Ebrahimi ensemble (15) | +0.020 [-0.002, +0.041], p=0.079 | -0.211 [-1.702, +1.197], p=0.793 | -0.004 [-0.014, +0.004], p=0.335 |
| Varadarajan | – | – | +0.052 [+0.017, +0.094], p=0.003 |
| FundusThick+ vs Varadarajan (AUROC) | – | – | +0.048 [+0.015, +0.086], p=0.007 |

## AUROC at the 320 um cut-off

- FundusThick ensemble: 0.947
- FundusThick+: 0.957
- FundusThick single: 0.914
- Ebrahimi single: 0.925
- DeepRT: 0.863
- FundusThick multi (single): 0.931
- FundusThick multi+bNLL+cw (single): 0.938
- Ebrahimi ensemble (15): 0.948
- Varadarajan: 0.893

## Referral at matched total OCT burden (referred + kept predicted positive); system ci-DME sensitivity

| Policy | burden 20% | burden 25% | burden 30% | burden 40% |
|---|---|---|---|---|
| uncertainty U | 80.9 | 89.9 | 91.0 | 92.1 |
| distance to 300 um | 80.9 | 89.9 | 94.4 | 97.8 |
| FundusThick+ p closest to 0.5 | 84.3 | 93.2 | 94.4 | 97.8 |
| lower CST threshold | 80.9 | 90.6 | 94.3 | 97.8 |
(no referral: burden 18.6%, sensitivity 78.7%)
