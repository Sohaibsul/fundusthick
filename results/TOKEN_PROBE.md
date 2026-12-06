# Stage A token probe (Amendment 11): token -> OCT thickness under the same patch

221063 test patches (3031 visits, 87 patients), pooled out-of-fold over 5 patient folds. Target = mean OCT-derived thickness (um) under the 16x16-pixel patch. "Beyond position" = r after removing the mean thickness of each patch position (training folds), i.e. what the token adds to "where on the retina it is".

| Tokens | r | MAE (um) | beyond-position r | alpha per fold |
|---|---|---|---|---|
| position-only | 0.242 | 39.3 | nan | - |
| aligned (block 24) | 0.546 | 34.7 | 0.508 | [1000.0, 1000.0, 1000.0, 1000.0, 10000.0] |
| zero-shot (block 24) | 0.539 | 35.0 | 0.500 | [1000.0, 1000.0, 1000.0, 10000.0, 10000.0] |
| aligned (block 18) | 0.515 | 35.5 | 0.471 | [1000.0, 10000.0, 10000.0, 10000.0, 10000.0] |
| zero-shot (block 18) | 0.512 | 35.6 | 0.468 | [1000.0, 10000.0, 10000.0, 10000.0, 1000.0] |
| aligned (block 12) | 0.487 | 36.3 | 0.439 | [1000.0, 10000.0, 1000.0, 10000.0, 10000.0] |
| zero-shot (block 12) | 0.489 | 36.1 | 0.441 | [1000.0, 10000.0, 10000.0, 10000.0, 10000.0] |
| shuffled (aligned, other visit) | 0.193 | 40.0 | 0.017 | [10000.0, 10000.0, 10000.0, 10000.0, 10000.0] |

Paired differences (patient-cluster bootstrap 1000): r | MAE | beyond-position r
- aligned (block 24) vs zero-shot (block 24): r +0.007 [-0.002, +0.015] | MAE -0.3 [-0.5, -0.0] | beyond-position r +0.008 [-0.002, +0.016]
- aligned (block 24) vs shuffled (aligned, other visit): r +0.353 [+0.278, +0.421] | MAE -5.3 [-7.3, -3.3] | beyond-position r +0.491 [+0.402, +0.565]
- aligned (block 24) vs position-only: r +0.304 [+0.230, +0.372] | MAE -4.6 [-6.6, -2.6] | beyond-position r +nan [+0.429, +0.578]
- aligned (block 18) vs zero-shot (block 18): r +0.003 [-0.002, +0.007] | MAE -0.1 [-0.2, +0.1] | beyond-position r +0.003 [-0.003, +0.008]
- aligned (block 12) vs zero-shot (block 12): r -0.002 [-0.006, +0.002] | MAE +0.1 [+0.0, +0.2] | beyond-position r -0.002 [-0.006, +0.003]
