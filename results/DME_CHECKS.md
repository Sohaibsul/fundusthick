# Stage A Amendment 13: DME threshold robustness and expert edema labels

## (1) DME threshold: 300 (headline), 305, 320 um (759 visits with clinical CST)

| Model | AUROC @300 | AUROC @305 | AUROC @320 | Sens / Spec @300 | Sens / Spec @305 | Sens / Spec @320 |
|---|---|---|---|---|---|---|
| odf_ebr | 0.920 | 0.926 | 0.925 | 74.2 / 92.2 | 74.7 / 93.2 | 66.2 / 94.8 |
| odf_ebrtok | 0.904 | 0.912 | 0.914 | 76.4 / 87.0 | 73.4 / 88.8 | 72.1 / 92.3 |
| odf_ebrtok_zs | 0.917 | 0.919 | 0.919 | 82.0 / 87.3 | 79.7 / 87.6 | 70.6 / 91.9 |
| ODF+ ens3 | 0.935 | 0.940 | 0.942 | 77.5 / 90.7 | 74.7 / 91.9 | 66.2 / 93.8 |
| Hybrid | 0.956 | 0.957 | 0.961 | 88.8 / 89.1 | 84.8 / 89.9 | 73.5 / 94.1 |
| Hybrid+ | 0.955 | 0.956 | 0.959 | 87.6 / 89.0 | 84.8 / 90.1 | 75.0 / 93.9 |

DME prevalence: 300 um 89, 305 um 79, 320 um 68 of 759 visits.

## (2) Expert (grader) edema labels on OCT B-scans: 185 visits, 87 patients

| Reference label | Positive visits | Score | AUROC [95% CI] |
|---|---|---|---|
| DRT/ME marked (edema) | 110 / 185 | ODF+ ensemble CST (fundus only) | 0.799 [0.723, 0.868] |
| DRT/ME marked (edema), visits with clinical CST | 110 / 183 | ODF+ ensemble CST (fundus only) | 0.797 [0.723, 0.864] |
| DRT/ME marked (edema), visits with clinical CST | 110 / 183 | Hybrid+ DME probability (fundus only) | 0.819 [0.757, 0.880] |
| DRT/ME marked (edema), visits with clinical CST | 110 / 183 | Clinical Spectralis CST (OCT machine) | 0.853 [0.792, 0.906] |
| DRT/ME or IRF marked (edema or fluid) | 168 / 185 | ODF+ ensemble CST (fundus only) | 0.780 [0.675, 0.866] |
| DRT/ME or IRF marked (edema or fluid), visits with clinical CST | 167 / 183 | ODF+ ensemble CST (fundus only) | 0.781 [0.677, 0.871] |
| DRT/ME or IRF marked (edema or fluid), visits with clinical CST | 167 / 183 | Hybrid+ DME probability (fundus only) | 0.814 [0.724, 0.892] |
| DRT/ME or IRF marked (edema or fluid), visits with clinical CST | 167 / 183 | Clinical Spectralis CST (OCT machine) | 0.755 [0.646, 0.864] |
