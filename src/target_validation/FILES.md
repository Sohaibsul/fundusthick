# Files in `src/target_validation/`

| File | What it does (from its header) |
|---|---|
| `gtdp_boundaries.py` | Graph-search (GTDP-style, Chiu 2010) refinement of ILM and BM. No training. For each boundary, a minimum-cost left-to-right path through a band of +-B px around the rule-based estimate; cost = 1 - normalised directional vertical gradient (ILM: dark-to-light going down; BM: light-to-dark going down, i.e. the lower edge of the RPE / Bruch's complex); moves of at most 1 px per column (8-connected). |
| `p1e1_chiu_auto.py` | Chiu 2015 automatic DME outputs shipped with the Duke data, scored with exactly our metrics (subject-averaged boundary MAE vs grader 1/2; pooled and per-B-scan fluid Dice; total thickness /diff/) next to our rule-based method and the U-Net (seed 0). |
| `p1e1_chiu_compare.py` | Metrics in Chiu 2015 style: (a) fluid Dice as mean over B-scans (Chiu Table 6), U-Net seed 0 vs grader 1, and grader 1 vs 2; (b) total retinal thickness (ILM->BM) absolute difference per column, rule-based vs grader 1 and grader 2 vs grader 1. |
| `p1e1_duke_unet.py` | P1-E1: OCT B-scan segmentation network on Duke DME (Chiu 2015). Plain 2D U-Net (base 32), 9 region classes (0 vitreous, 1..7 layers between the 8 manual boundaries, 8 below BM) + 1 fluid channel. Labels: grader 1, loss only on annotated columns (region) / annotated B-scans (fluid). 5-fold by subject (2 subjects per fold), seed s. Inputs: Duke 255-padding -> 0, /255, crop columns to the annotated s |
| `p1e1_gtdp_eval.py` | (no header) |
| `p1e1_rescore_unet.py` | Re-score saved Duke U-Net predictions with a robust boundary read-out: per column, the longest contiguous run of retina classes (1..7) gives ILM (first row) and BM (last row + 1). The first version took the first pixel with class >= 1 / == 8, which isolated noise pixels in the vitreous / choroid break. Fluid: largest-run masking (fluid only inside the retina run). |
| `p1e1_rescore_unet_inside.py` | Same post-hoc read-out as p1e1_rescore_unet.run_bounds: fluid kept inside the longest contiguous retina run (classes 1..7) per column. |
| `p1e1_rule_bias.py` | Signed error of the rule-based ILM/BM on Duke (pred - grader1), per subject, and split by fluid / no-fluid columns. |
| `p1e1_rule_loso_offset.py` | What a constant per-boundary offset would give: offset learned on 9 subjects (median signed error), applied to the 10th (LOSO). Analysis only; the OLIVES targets are NOT changed by this script. |
| `p1e1_rule_on_duke.py` | P1-E1 step 3: score the existing rule-based ILM/BM extractor (v7 oct_thickness.boundaries, unchanged) on Duke DME (Chiu 2015) against both expert graders. Boundary rows: 0 = ILM, 7 = BM. Only columns annotated by the grader(s) are scored. MAE in px and um (3.87 um/px axial, Spectralis); inter-grader MAE as the ceiling. Bootstrap CI over subjects (10). |
| `p1e1c_loso.py` | P1-E1c: LOSO-selected graph-search boundaries on Duke DME (no training). See protocol_log.md. |
| `p1e1d_region_dice.py` | P1-E1d (2026-11-25): the P1-E1c LOSO boundaries scored as a SEGMENTATION of the retina (region ILM..BM) on Duke DME, no training, no new selection. Same 10 subjects, same B-scans, same leave-one-subject-out config + offset choice (against grader 1) as P1-E1c. Per A-scan column the retina is the interval [ILM, BM); overlap is computed with sub-pixel boundaries. Columns: those where both graders dre |
| `p1e1e_thickness.py` | P1-E1e (protocol_log 2026-11-26): diagnostic + thickness-aware LOSO selection of the Duke graph-search boundaries (no training). |
| `p1e2a_thickened.py` | (no header) |
