# Literature baselines on OLIVES (Amendment 14)

## ci-DME (clinical CST >= 300 um): 759 visits, 89 ci-DME

| Model | Uses clinical DME labels in training? | AUROC |
|---|---|---|
| Varadarajan 2020 (Inception-v3 classifier, re-implemented) | yes | 0.891 |
| ODF+ ensemble (ours, calibrated CST) | no (calibration only) | 0.935 |
| Hybrid+ (ours, DME probability) | yes | 0.941 |

- Hybrid+ vs Varadarajan: AUROC +0.050 [+0.015, +0.091]
- ODF+ ensemble vs Varadarajan: AUROC +0.044 [+0.004, +0.090]

## Graders' edema label (DRT/ME on any B-scan): 183 visits, 110 edema

| Model | AUROC |
|---|---|
| Varadarajan 2020 | 0.801 |
| ODF+ ensemble | 0.797 |
| Hybrid+ | 0.819 |
- Hybrid+ vs Varadarajan: AUROC +0.018 [-0.047, +0.079]
