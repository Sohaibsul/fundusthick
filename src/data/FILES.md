# Files in `src/data/`

| File | What it does (from its header) |
|---|---|
| `build_targets.py` | Stage A v8 (2026-10-22): dense OCT-derived targets on the IR-fundus grid for every OLIVES eye-visit (no clinical label used). Grid = 56 x 56 cells over the 224-px IR input (4 px per cell). The 6 x 6 mm OCT cube covers a square box of the fundus: fixed box : Spectralis geometry (20 deg cube inside the 30 deg IR image): side 2/3 of the image, centred, B-scan 1 at the bottom (the dominant VAM orienta |
| `dme_checks.py` | Stage A Amendment 13 (2026-10-27): two checks of the DME result, no training (saved out-of-fold predictions only). (1) Robustness to the DME threshold: CST >= 300 (headline), 305 and 320 um (DRCR.net Spectralis cut-offs, women / men). Score = calibrated CST of each model (Hybrid rows: their ridge CST); AUROC, and sensitivity / specificity at the same cut-off. (2) Expert (doctor) edema label: a vis |
| `oct_thickness.py` | Stage A v8 (2026-10-22): retinal thickness maps from the raw OLIVES OCT volumes (CPU only, no labels used). |
| `olives_index_v2.py` | OLIVES index v2 = v1 (common/splits/olives_index.csv, unchanged rows and rids) + the eye-visits that v1 and v4 dropped. |
| `register_vam.py` | Stage A v8 (2026-10-22): OCT -> IR-fundus registration from the Vessel-Anchored Matcher (VAM), for every OLIVES eye-visit. For a visit in test fold k the VAM model of fold k is used (it never saw the patient). The OCT en-face feature map (16 x 16) is the template; its best position / size / orientation on the IR feature map (48 x 48, stride 8 of the 384-px IR) gives the location of the OCT cube on |
