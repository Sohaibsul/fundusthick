# Stage A token probe (Amendment 11): token -> OCT thickness under the same patch

221063 test patches (3031 visits, 87 patients), pooled out-of-fold over 5 patient folds. Target = mean OCT-derived thickness (um) under the 16x16-pixel patch. "Beyond position" = r after removing the mean thickness of each patch position (training folds), i.e. what the token adds to "where on the retina it is".

| Tokens | r | MAE (um) | beyond-position r | alpha per fold |
|---|---|---|---|---|
| position-only | 0.242 | 39.3 | nan | - |
| aligned (block 24) | 0.546 | 34.7 | 0.508 | [1000.0, 1000.0, 1000.0, 1000.0, 10000.0] |
| zero-shot (block 24) | 0.539 | 35.0 | 0.500 | [1000.0, 1000.0, 1000.0, 10000.0, 10000.0] |
| thickness-trained LoRA (block 24) | 0.543 | 34.8 | 0.504 | [1000.0, 1000.0, 1000.0, 1000.0, 10000.0] |
| shuffled (aligned, other visit) | 0.193 | 40.0 | 0.015 | [10000.0, 10000.0, 10000.0, 10000.0, 10000.0] |

Paired differences (patient-cluster bootstrap 1000): r | MAE | beyond-position r
- thickness-trained LoRA (block 24) vs aligned (block 24): r -0.003 [-0.006, +0.001] | MAE +0.1 [-0.1, +0.3] | beyond-position r -0.004 [-0.007, +0.000]
- thickness-trained LoRA (block 24) vs zero-shot (block 24): r +0.004 [-0.005, +0.013] | MAE -0.2 [-0.5, +0.1] | beyond-position r +0.004 [-0.005, +0.014]
- aligned (block 24) vs zero-shot (block 24): r +0.007 [-0.002, +0.015] | MAE -0.3 [-0.5, -0.0] | beyond-position r +0.008 [-0.002, +0.017]
