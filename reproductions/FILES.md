# Files in `reproductions/`

| File | What it does (from its header) |
|---|---|
| `eval_baselines.py` | Amendment 14: literature baselines re-run on OLIVES (same 5 patient folds), compared with our Stage A models. Varadarajan 2020 (Inception-v3 ci-DME classifier): AUROC vs clinical ci-DME (CST >= 300 um, 759 visits) and vs the graders' edema label, paired patient bootstrap against ODF+ ensemble (calibrated CST) and Hybrid+ (DME probability). Holmberg 2020 (DeepRT) is scored by eval_odf.py like every |
