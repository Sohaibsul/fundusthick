# Files in `src/tokens/oct_alignment/`

| File | What it does (from its header) |
|---|---|
| `a3_post.py` | A3: post-training improvements for one A2 fold, chosen on that fold's validation fold, applied once to its test fold. |
| `a4_biomarker_probe.py` | A4: OLIVES biomarker prediction from Stage A out-of-fold embeddings (what Stage C will consume), zero-shot vs fine-tuned. Labels: Biomarker_Clinical_Data_Images.csv, per eye-visit = max over its labelled B-scans (as v4). Only biomarkers with >= 10 positive and >= 10 negative eye-visits are scored. Classifier: standardised L2 logistic regression (C=1, fixed, no tuning), trained on 4 patient folds a |
| `eval_retrieval.py` | Fixed Stage A retrieval evaluation (dedup records, pessimistic ties, both directions, CI, gallery size, chance). |
| `fit_gap.py` | Over/under-fitting diagnostic: retrieval on the TRAINING visits vs the validation visits for one checkpoint. Galleries differ in size, so each row also gives R@1 on a random training subset of the same size as validation (gallery-size matched), which is the number to compare with validation. Writes results/fit_gap_<tag>.json. |
| `octcube_common.py` | Shared Stage A pieces: OCTCube-IR model loading, cached OLIVES dataset, retrieval metrics. |
| `paired_tests.py` | Paired bootstrap on per-query R@1 hits (same queries, same gallery), from saved embeddings only (CPU). 1. v4val head-to-head: v6 recipe retrained on the v4 split vs the v4 checkpoints (plain and dual-softmax) 2. A2: zero-shot vs fine-tuned, pooled over all 5 test folds (each fold ranked within its own gallery) Writes stage_a/results/paired_tests.txt. |
| `paired_tests_v2.py` | Paired bootstrap for Stage A v2 (5 patient-level test folds, v2 index): v2-data model vs v1-data model vs zero-shot. Every model is ranked within the same fold gallery; queries are pooled over the 5 folds. CPU only, from saved embeddings. Writes stage_a/results_v2/paired_a2_v2.txt. |
| `select_recipe.py` | Pick the A1 recipe with the best validation mean R@1 (fold 1). Only validation numbers are read; the test fold is never looked at. |
| `summarize.py` | Collect every Stage A result written so far into stage_a/results/RESULTS_stage_a.md (safe to run at any time; only reads files). Sections: A0 v4 checkpoints under the fixed metric, A1 recipe selection (validation fold), A2 5-fold test, literature. |
| `test_gradcache.py` | Correctness checks for the GradCache step in train_align.py. 1) eval mode (deterministic): gradients from GradCache with chunk 2 == plain full-batch backprop (batch 4). 2) train mode: RandContext replays dropout / drop-path exactly (two forwards under the same context give identical outputs). |
| `train_align.py` | Stage A v6: fine-tune OCTCube-IR on OLIVES (OCT volume <-> IR fundus) with large contrastive batches on a 10 GB GPU. |
