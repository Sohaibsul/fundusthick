# Paper 1: extended metrics (out of fold)

## Thickness maps (all test visits with an OCT target)

| Model | n | RMSE | MAE | SSIM | PSNR (dB) | MAE centre 1 mm | MAE inner ring | MAE outer ring |
|---|---|---|---|---|---|---|---|---|
| DeepRT (Holmberg 2020) | 3016 | 58.5 | 45.0 | 0.35 | 18.9 | 67.2 | 47.5 | 42.8 |
| Ebrahimi 2026 U-Net | 3016 | 48.9 | 36.8 | 0.48 | 20.5 | 49.0 | 35.9 | 35.8 |
| FundusThick, single | 3016 | 48.2 | 36.1 | 0.48 | 20.6 | 48.7 | 35.4 | 35.2 |
| FundusThick, ensemble | 3016 | 46.8 | 34.8 | 0.50 | 20.9 | 45.7 | 33.7 | 34.0 |

## CST agreement (759 labelled visits)

| Model | Pearson r | ICC(2,1) | Lin CCC | RMSE | MAE | MAE <250 | MAE 250-300 | MAE 300-400 | MAE >400 |
|---|---|---|---|---|---|---|---|---|---|
| DeepRT | 0.426 | 0.329 | 0.329 | 63.4 | 38.9 | 37.3 | 24.6 | 45.4 | 202.7 |
| Ebrahimi U-Net | 0.704 | 0.676 | 0.676 | 50.1 | 32.3 | 28.1 | 24.0 | 39.1 | 139.1 |
| FundusThick, single | 0.730 | 0.710 | 0.710 | 47.9 | 32.4 | 34.6 | 23.4 | 38.5 | 116.8 |
| FundusThick, ensemble | 0.757 | 0.727 | 0.727 | 45.7 | 29.8 | 30.4 | 20.8 | 38.4 | 119.5 |
| FundusThick+ | 0.791 | 0.767 | 0.766 | 42.8 | 27.8 | 26.9 | 20.2 | 38.4 | 105.9 |
Visits per range: [np.int64(205), np.int64(465), np.int64(48), np.int64(41)]

## ci-DME (89 of 759 positive)

| Model | AUROC | AUPRC | Sens@90% spec | Sens | Spec | PPV | NPV | F1 |
|---|---|---|---|---|---|---|---|---|
| DeepRT | 0.824 | 0.503 | 50.6 | 61.8 | 84.3 | 34.4 | 94.3 | 0.442 |
| Varadarajan 2020 | 0.891 | 0.596 | 70.8 | 75.3 | 87.8 | 45.0 | 96.4 | 0.563 |
| Ebrahimi U-Net | 0.920 | 0.694 | 75.3 | 74.2 | 92.2 | 55.9 | 96.4 | 0.638 |
| FundusThick, single | 0.911 | 0.708 | 75.3 | 78.7 | 88.2 | 47.0 | 96.9 | 0.588 |
| FundusThick, ensemble | 0.943 | 0.755 | 77.5 | 78.7 | 89.4 | 49.6 | 96.9 | 0.609 |
| FundusThick+ | 0.939 | 0.736 | 85.4 | 55.1 | 97.8 | 76.6 | 94.2 | 0.641 |

Paired DeLong tests (AUROC difference, two-sided p):
- FundusThick, ensemble vs Varadarajan 2020: +0.052, p = 0.0024
- FundusThick, ensemble vs Ebrahimi U-Net: +0.023, p = 0.0136
- FundusThick, ensemble vs DeepRT: +0.119, p = 0.0000
- FundusThick+ vs Varadarajan 2020: +0.048, p = 0.0006
- FundusThick, ensemble vs FundusThick, single: +0.032, p = 0.0030

## Calibration of DME probabilities

| Model | Brier score | Brier (prevalence-only) | ECE (10 bins) |
|---|---|---|---|
| Varadarajan 2020 | 0.1083 | 0.1035 | 0.109 |
| FundusThick+ | 0.0545 | 0.1035 | 0.036 |

## Uncertainty

- Coverage of CST +- 1.96 U: 95.9% (nominal 95%)
- AURC of the DME error rate: ours 0.0674, random 0.1193, oracle 0.0074 (lower is better)
- DME error rate among the 80% most certain visits: 5.8% (all visits 11.9%)
