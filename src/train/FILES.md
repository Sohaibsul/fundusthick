# Files in `src/train/`

| File | What it does (from its header) |
|---|---|
| `train_dme_cls.py` | Baseline (Amendment 14): Varadarajan et al. 2020, Nat. Commun. 11, 130 -- an Inception-v3 classifier (Gulshan et al. recipe) that predicts OCT-derived ci-DME from the fundus photograph, multi-task with intraretinal fluid (IRF) and subretinal fluid (SRF) presence. Re-implemented on OLIVES IR fundus, same 5 patient folds as ODF+: ImageNet Inception-v3 (timm inception_v3.tv_in1k), input 299 x 299, th |
| `train_odf.py` | Stage A v8 novelty (2026-10-22): OCT-Distilled Fundus (ODF) head - dense OCT knowledge on the IR fundus, fundus-only at test time. |
