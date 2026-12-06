# Stage A novelty: Vessel-Anchored Matcher (VAM) vs baselines on OLIVES (5 patient folds, identical test queries)

| Method | Queries | Fundus->OCT R@1 | OCT->fundus R@1 | R@5 (f->o) | R@10 (f->o) | MRR (f->o) | Patient-level R@1 |
|---|---|---|---|---|---|---|---|
| Published OCTCube-IR, zero-shot (Nature BME 2026) | 3038 | 20.3 | 15.3 | 55.3 | 74.0 | 0.367 | 85.2 |
| CLIP-style dual encoder, middle B-scan (Sci Rep 2024 / Thesis 1) | 3038 | 3.0 | 3.1 | 12.6 | 21.0 | 0.094 | 28.4 |
| CLIP-style dual encoder, en-face (ablation) | 3038 | 1.9 | 1.8 | 7.8 | 14.3 | 0.066 | 21.9 |
| Fine-tuned OCTCube-IR (our previous Stage A) | 3038 | 32.2 | 30.0 | 73.8 | 88.2 | 0.504 | 94.0 |
| VAM: vessel-anchored matcher alone (novel) | 3038 | 5.4 | 8.7 | 21.2 | 32.5 | 0.144 | 48.6 |
| VAM + fine-tuned OCTCube-IR (novel, final) | 3038 | 31.3 | 32.2 | 73.3 | 88.2 | 0.499 | 95.0 |

Paired bootstrap (5000 query resamples), R@1 difference in points:

- VAM: vessel-anchored matcher alone (novel) vs Fine-tuned OCTCube-IR (our previous Stage A), f2o: -26.8 [-28.5, -25.0]
- VAM: vessel-anchored matcher alone (novel) vs Fine-tuned OCTCube-IR (our previous Stage A), o2f: -21.3 [-23.2, -19.4]
- VAM: vessel-anchored matcher alone (novel) vs Published OCTCube-IR, zero-shot (Nature BME 2026), f2o: -14.9 [-16.4, -13.3]
- VAM: vessel-anchored matcher alone (novel) vs Published OCTCube-IR, zero-shot (Nature BME 2026), o2f: -6.6 [-8.1, -5.0]
- VAM: vessel-anchored matcher alone (novel) vs CLIP-style dual encoder, en-face (ablation), f2o: +3.5 [+2.6, +4.4]
- VAM: vessel-anchored matcher alone (novel) vs CLIP-style dual encoder, en-face (ablation), o2f: +6.8 [+5.8, +7.9]
- VAM + fine-tuned OCTCube-IR (novel, final) vs Fine-tuned OCTCube-IR (our previous Stage A), f2o: -0.9 [-2.1, +0.3]
- VAM + fine-tuned OCTCube-IR (novel, final) vs Fine-tuned OCTCube-IR (our previous Stage A), o2f: +2.2 [+1.3, +3.2]
- VAM + fine-tuned OCTCube-IR (novel, final) vs Published OCTCube-IR, zero-shot (Nature BME 2026), f2o: +11.0 [+9.4, +12.7]
- VAM + fine-tuned OCTCube-IR (novel, final) vs Published OCTCube-IR, zero-shot (Nature BME 2026), o2f: +16.9 [+15.1, +18.7]
