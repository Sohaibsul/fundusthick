# Dated protocol log: entries for this paper

Extract of the dated pre-registration and result log: the entries that concern this paper, unchanged and in date order. Each entry was written before the corresponding results were read.

## PLANNED (rules fixed now)
P2-E4  IDRiD 5-fold CV (81 imgs, official 27 test spread over folds), control vs PBR-Net, 3 seeds, scale 0.40, final recipe.
       Report per-fold + mean±sd MA AUPR/Dice/IoU (both metrics); head effect CI by pooled image bootstrap. No adoption; evaluation.
P3-E0  Sanity: ResNet-50 and ConvNeXt-T with the exact Stage C preprocessing on DDR; test on DDR + IDRiD grading (103/516).
       Duplicate check DDR train vs test: pHash Hamming <= 6 or embedding cosine > 0.97; report counts; re-test without duplicates.
P1-E1  Duke DME (Chiu 2015): score the existing rule-based ILM/BM extractor against both graders (boundary MAE um);
       train 2D U-Net layer+fluid net, leave-one-patient-out. Adopt network targets only if boundary MAE < rule-based.
P1-E2  En-face thickened-region (>300 um) and IRF masks on OLIVES as extra Stage A heads; same folds as the paper;
       report Dice/AUPR with patient-cluster bootstrap. Existing thickness/biomarker heads unchanged.

## 2026-11-20  P1-E1 step 3  rule-based ILM/BM on Duke DME (evaluation only)
Rule-based extractor unchanged; only Duke's 255-valued export padding set to 0 before it (format, not tuning).
RESULT: ILM MAE 8.9 / 8.1 um (grader 1 / 2), BM 9.8 / 10.4 um; inter-grader 4.9 / 4.9 um; 110 B-scans, 10 subjects, CI by subject bootstrap.

## 2026-11-20  P1-E1 network (before training)
Plain U-Net, 9 region classes + fluid, grader-1 labels, 5-fold by subject (folds fixed seed 0), 150 epochs, seeds 0/1/2.
Report ILM/BM MAE and pooled fluid Dice vs both graders, inter-grader ceiling (fluid Dice 0.689; boundaries 4.9 um).
Adoption for OLIVES targets: network ILM and BM MAE vs grader 1 both below rule-based (8.9 / 9.8 um), mean of 3 seeds.

## 2026-11-20  P1-E2a  en-face thickened-region segmentation from the existing Stage A model (no retraining)
Prediction: per grid cell p = P(thickness > 300 um) = 1 - Phi((300 - mu) / sigma) from the saved out-of-fold odf_ebrx test maps
(5 folds, every OLIVES visit tested once). Target: OCT-derived thickness map (thick_fixed) > 300 um, cells with valid OCT only.
Metrics: pooled AUPR, Dice at p >= 0.5, per-visit Dice on visits with any thickened cell; patient-cluster bootstrap 2000.
Baseline: mu-only mask (mu > 300). Threshold 300 um fixed in advance (plan); no tuning on test.

## 2026-11-20  P1-E1 network, seed 0 result + POST-HOC read-out change
Pre-specified read-out (first pixel class>=1 / ==8): ILM 92.8 um, BM 116.8 um, fluid Dice 0.363 (vs g1) -> read-out broken by isolated noise pixels.
POST HOC (decided after seeing seed-0 test numbers; reported as such): longest contiguous retina run per column, fluid kept inside it.
Seed 0 re-scored: ILM 14.1 / 14.0 um, BM 12.0 / 12.6 um (g1/g2); fluid Dice 0.526 / 0.542 (inter-grader 0.689).
Adoption rule (network boundaries < rule-based 8.9/9.8 um) NOT met -> OLIVES thickness targets stay rule-based (Stage A unchanged).
The network is used only for the fluid masks (the rule-based method has no fluid output). Seeds 1-2 scored with the same post-hoc read-out.

## 2026-11-20  P1-E1 reference: Chiu 2015 automatic outputs (shipped in the Duke .mat files), same metrics as ours (vs grader 1)
ILM / BM MAE (um): ours rule-based 8.7 / 9.0; Chiu DME KR+GTDP 5.7 / 5.1; grader 2 4.9 / 4.9.
Total thickness |diff| (um): ours 15.8; Chiu 5.6; grader 2 6.8.  Fluid Dice pooled: Chiu 0.627, our U-Net s0 0.526, grader 2 0.689.
Rule-based ILM bias -1.4 px (too high), BM error doubles under fluid (14.6 vs 7.4 um). LOSO integer offset: ILM 7.6, BM 8.1 um.
Note: the Chiu paper reports per-layer thickness differences only (overall 5.22 +- 5.81 um; inter-manual 4.30 +- 2.38 um).

## 2026-11-20  P1-E1b graph-search (GTDP-style) refinement of the rule-based ILM/BM (no training), Duke DME vs grader 1
code/gtdp_boundaries.py: min-cost path in a +-band around the rule estimate, directional vertical gradient cost, moves <= 2 px/col.
band 6: ILM 5.8, BM 5.6, thickness 8.6 um.  band 10: ILM 5.3, BM 5.3, thickness 7.8 um.  (rule-based 8.7 / 9.0 / 15.8;
Chiu 2015 5.7 / 5.1 / 5.6; inter-grader 4.9 / 4.9 / 6.8). The band was compared on Duke itself -> Duke is a development set for
this choice; both bands reported. Next: apply band 10 to OLIVES only if the user approves the Stage A rebuild.

## 2026-11-20  STAGE A v2 PRE-REGISTRATION (written before any OLIVES result of the new targets is read)
Decision fixed now: Stage A v2 = Stage A v1 with ONE change, the OCT boundaries (rule-based + graph-search refinement, band 10,
validated on Duke: ILM 5.3 / BM 5.3 um vs 8.7 / 9.0). Same model (odf_ebrx), recipe, seeds, 15-network ensemble and patient folds.
v2 is the reported Stage A whatever its OLIVES numbers are; v1 stays as the ablation row ("rule-based targets"). No mixing:
all v2 files live in phase32/stage_a_v2; v1 files in v7/v9 are read-only. Stage C M2+OCT is recomputed from v2 in its own folder
and reported next to the v1-based M2+OCT. Target check (no model): OCT-derived CST vs clinical CST (759 visits), v1 r 0.824 / MAE 23.8.

## 2026-11-20  STAGE A v2 SCOPE (fixed before any v2 model result; reason: the IR foundation-token caches of the v1 ensemble
members were deleted and OCTCube/RETFound-Green token encoders cannot be rebuilt within the deadline)
Like-for-like target ablation on the two token-free models, 3 seeds each, 5 patient folds, identical recipe:
  odf_ebrx (our U-Net + heteroscedastic NLL+SSIM + biomarker head; the model behind the Stage C OCT-transfer features) and
  odf_ebr (Ebrahimi baseline, MSE+SSIM). Arms: v1 targets (rule-based) vs v2 targets (graph-search). Seed 0 v1 runs reused from v7;
  seeds 1-2 for v1 retrained here (stage_a_v2/v1_seeds). Primary: out-of-fold clinical CST r, MAE, ci-DME AUROC of the 3-seed means,
  paired patient bootstrap. Reported whatever the sign. The v1 ens15 headline stays unchanged and is not mixed with v2.
Stage C: OCT-transfer features recomputed from v2 odf_ebrx fold models; M2+OCT(v2) fitted exactly like M2+OCT(v1) and reported beside it.
2026-11-20 16:40  Stage A v2 run 1 aborted before any result was read: 1,759 visits (TREX DME arms) had no OCT on disk (partial
extraction); targets covered 18% vs 42%. Fixed by extracting TREX DME from Datasets/OLIVES.tar; maps/targets/training restarted from scratch.

## 2026-11-20  Leakage check (no results involved)
Stage A OLIVES: 87 patients, 0 in more than one fold; validation fold k+1 is also patient-level; v2 targets keep the v1 folds.
MAPLES official split: no train/test overlap. e-ophtha in-domain folds were split by image and 104 of 143 folders crossed folds ->
regrouped by folder (no folder crosses folds); this run had not started (deferred), so no result was affected.

## 2026-11-21  P1-E1c  better Duke boundaries without training (written before any P1-E1c result is read)
Problem: P1-E1b chose band 10 on Duke itself (Duke = development set). Fix + improvement: leave-one-subject-out (LOSO) selection.
Candidates per boundary (ILM, BM separately): Gaussian sigma {(1,2),(2,3),(3,4)}, band {6,10}, second pass (none / +-3 px band, sigma (1,1.5)),
sub-pixel parabolic peak (off/on), median smoothing of the path (off / 5 columns); plus a constant offset = median signed error.
For each held-out subject: choose the config and offset on the other 9 subjects (mean of subject-mean abs error), apply once to the
held-out subject. Report LOSO ILM / BM / thickness error vs grader 1 (and grader 2), next to Chiu 2015 (5.7/5.1/5.6) and inter-grader
(4.9/4.9/6.8). The LOSO number is the headline; the old band-10 number stays as the development result.
RESULT P1-E1c (LOSO, 10 subjects, vs grader 1): ILM 4.77 um | BM 5.01 um | thickness 7.28 um (vs grader 2: 4.79 / 5.70 / 7.89).
Chosen in all 10 folds: band 10, sub-pixel peak on, 5-column median; sigma (3,4) ILM (9/10), (2,3) BM (10/10); no second pass;
offsets ILM about -0.4 px, BM about +0.05 px. vs Chiu 2015 5.7 / 5.1 / 5.6 and inter-grader 4.9 / 4.9 / 6.8: ILM and BM at or below
inter-grader level; thickness still above Chiu. OLIVES targets are NOT rebuilt with this (no time to retrain Stage A; v2 targets stay).

## 2026-11-21  P1-E4  Stage A v3 = OLIVES targets rebuilt with the P1-E1c LOSO boundaries (written before any v3 result)
Same recipe as v2 (odf_ebrx and Ebrahimi ebr, seeds 0-2, same patient folds), only the boundary extractor changes (gtdp_boundaries.refine_v3).
Separate folder stage_a_v3; v1/v2 results untouched. Comparison: v3 vs v2 3-seed out-of-fold clinical CST r / MAE / ci-DME AUROC,
paired patient bootstrap; target check (OCT CST vs clinical CST) first. Adopt v3 for later stages only if CST MAE is lower and the
AUROC is not lower by more than 0.01; otherwise v2 stays. Queued after the v2 oversampling arm.

## 2026-11-21  P1-E5  ours (ebrx) vs Ebrahimi (ebr) on v2 - POST HOC analysis (v2 test results already seen)
3-seed: ebrx r 0.714 / MAE 31.2 / AUROC 0.925; ebr 0.742 / 29.9 / 0.937; 6-net ebr+ebrx 0.740 / 29.8 / 0.935.
Only ebrx gives an uncertainty: SD-error rho 0.293; MAE on the 80% most certain visits 22.0 um (ebr has no SD).
Hybrid (6-net mean, ebrx SD for referral): MAE 29.8 all, 23.2 @90%, 21.2 @80%, 20.6 @70%.
PRE-REGISTERED for v3 (before any v3 result): final FundusThick = 6-net ebr+ebrx mean with the ebrx SD; report all visits and 80% most certain.

## 2026-11-21  P1-E6  does the OCT-supervised Stage A see DME on COLOUR fundus? IDRiD grading DME labels (before any result is read)
Model unchanged: v7 odf_ebrx 5 fold models via ft_ddr.py (DDR->IR-like: central 30 deg, one channel, intensity matched to OLIVES IR).
Only the input channel varies: green (current), red, gray (luminance). Label: IDRiD "Risk of macular edema" (0/1/2); DME = grade >= 1.
Primary score = ft_cst (predicted central thickness). Channel chosen by AUROC(ft_cst, DME) on the 413 TRAIN images; the chosen
channel is scored ONCE on the 103 TEST images (AUROC with bootstrap CI; also grade-2 AUROC). Secondary: logistic regression on the
8 ft features, fitted on train, scored on test. Train and test written to separate files (names collide in IDRiD).
RESULT P1-E6: train AUROC(ft_cst, DME>=1) green 0.510 | red 0.575 | gray 0.504 -> red. TEST once (red, n=103): ft_cst AUROC 0.656
[0.546, 0.759], grade-2 0.650; logistic on 8 ft features (fit on train) 0.753 [0.655, 0.838].
Reading: the current green-channel transfer carries almost no DME signal on colour fundus (0.51); red, the channel closest to
near-infrared, carries a weak but above-chance signal. Caveat: IDRiD DME grade is defined by hard exudates near the fovea, not by
measured thickness. Implication: Stage C OCT features should be recomputed with the red channel (choice made on IDRiD-train).

## 2026-11-23  RESULTS P1-E3 (oversampling) and P1-E4 / P1-E5 (Stage A v3); code stage_a_v3/code/eval_v3.py, output stage_a_v3/results/eval_v3.txt
Note: the machine was off from about 2026-11-21 09:00 to 2026-11-23 08:56. Stage A v2-OS and v3 had finished before; CV / DDR resumed from DONE files.
P1-E3 (validation only, 3 seeds): overall val map MAE 32.97 -> 33.10, thick visits (OCT CST > 400, n 96) 99.95 -> 100.22 -> NOT adopted.
  Test, reported anyway: v2_ebrx_os r 0.726 / MAE 30.4 / AUROC 0.927 vs v2_ebrx 0.714 / 31.2 / 0.925; dMAE -0.8 [-4.0, +1.5] (n.s.).
P1-E4 target check (OCT CST vs clinical CST, 759): v2 r 0.841 / MAE 16.4 / AUROC 0.987; v3 0.835 / 16.6 / 0.986 (about equal).
P1-E4 3-seed clinical CST (759 visits): ebrx v2 0.714 / 31.2 / 0.925 -> v3 0.736 / 30.5 / 0.932 (dMAE -0.7 [-4.9, +2.1]);
  ebr v2 0.742 / 29.9 / 0.937 -> v3 0.742 / 29.8 / 0.934 (dMAE -0.1 [-1.3, +1.1]). Both meet the rule (MAE lower, AUROC drop <= 0.01) -> v3 ADOPTED. All gains n.s.
P1-E5 final (6-net ebr+ebrx mean, ebrx SD): v2 r 0.740 / MAE 29.8 / AUROC 0.935 / MAE@80% 21.2; v3 r 0.746 / MAE 29.5 / AUROC 0.938 / sens 80 / spec 92 / MAE@80% 21.6.
  v3 - v2 final: dMAE -0.3 [-2.0, +1.0], dAUROC +0.003 [-0.008, +0.015] (n.s.). v3 ebrx vs v3 ebr: dr -0.006 [-0.039, +0.021] (gap closed, n.s.).
FundusThick for the thesis = v3 final (6-net mean + ebrx SD).
RESULT P1-E1 network, 3 seeds (post-hoc read-out, p1e1_rescore_unet.py; mean of seeds 0-2): ILM 15.3 / 15.3 um, BM 13.5 / 14.1 um (g1/g2),
  fluid Dice 0.526 / 0.542 (seeds 0.526, 0.493, 0.559 vs g1). Chiu 2015 fluid Dice 0.627, inter-grader 0.689. Boundaries stay graph-search (P1-E1c).
2026-11-23 Paper 1 v2: Duke fluid U-Net moved to thesis only (not in paper); boundaries + en-face segmentation kept.
## 2026-11-23: Paper 1 revised after internal review (writing only, no new training)
- Reframed as benchmark + biomarker + calibrated referral; token fusion = ablation; colour transfer = exploratory. Four contributions, consistent.
- Conformal check (ens15_oof.csv, read-only): residuals out-of-fold; Mondrian marginal 92.6% driven by fold 0 (77.5%; other folds 91.9-99.4%); patient-bootstrap CI 87.9-96.8%; global U conformal 94.1%; bins 534/138/87.
- Cost: 4.84 M (base) / 5.03-5.12 M (token) params, 76 M for 15 nets, DeepRT 32.4 M; CPU 42 / 46 ms per image (4 threads, i7-14700, during training).
- Target stats: mean 326, SD 66 um (normalisation constants 280/60 not tuned).
- Backup: papers/p1/main_before_review.tex. Output: papers/out/Paper1_FundusThick_v3_*.

## 2026-11-23 (later): Paper 1 second internal review (calculation + writing only)
- Referral baselines (ens15_oof.csv, read-only): at matched burden 24%, refer by U sens 88.8 / kept MAE 21.6; by predicted CST 89.9 / 20.0; by closeness to 300 89.9 / 29.0. corr(U, pred CST) 0.80. -> referral by U is a negative result; removed from title/abstract claims.
- Model identity: Table 3 "single" = odf_ebrtok_multi (r 0.730, AUROC 0.911); Fig 4 aligned-token row = odf_ebrtok (0.720 / 0.904); Table 9 FundusThick = odf_ebrx 3-seed.
- Prediction range: max 654 um, 99th pct 489 um (no saturation at 420; reviewer claim not adopted).
- Added Arcadu 2019 (IOVS 60(4):852-857, doi 10.1167/iovs.18-25634, verified on Crossref). Fixed bib encoding.

## 2026-11-23 (later): Paper 1 third internal review (writing + bib only)
- Variant names: FundusThick-Base (odf_ebrx), -OCT (odf_ebrtok), -Multi (odf_ebrtok_multi, adopted single; Table 3/4 single rows verified: r 0.730, CST RMSE 47.9, MAE>400 116.8).
- Holm within Table 3 families: r (5 tests) Ebrahimi single adj p 0.08; AUROC (6 tests) adj p 0.057.
- Map metrics n=3,016: 22 visits with <500 valid target cells excluded (eval_metrics_p1.py rule).
- Bib: full author lists from Crossref/arXiv (no "others"); RETFound = main authors + consortium as group author; Sun pages 585-595.
- Target-version table moved to Appendix A.

## 2026-11-25 — P1-E1d (written before running): OCT retina-region segmentation metrics on Duke DME
- User request: report the Stage A OCT boundary extraction also as a segmentation result (thesis = multimodal DR segmentation).
- No training, no new selection: the P1-E1c LOSO boundaries (config + offset chosen per held-out subject on grader 1) define the retina region [ILM, BM) per A-scan. Dice / IoU vs grader 1, vs grader 2, and grader 1 vs grader 2 as reference; columns where both graders drew both boundaries; per-subject pooled, mean over 10 subjects, subject-bootstrap 95% CI. Code: code/p1e1d_region_dice.py -> results/P1-E1d_region_dice.json.
- Caveat fixed in advance: a full-retina region Dice is dominated by the retina interior and will be close to 1; the boundary / thickness errors (P1-E1c) stay the headline, Dice is supplementary. OCT fluid segmentation not done (future work).
RESULT P1-E1d (110 B-scans, 10 subjects, 58,164 columns): retina-region Dice / IoU [subject-bootstrap 95% CI]
  extractor vs grader 1: 0.9860 [0.9838, 0.9876] / 0.9724 | vs grader 2: 0.9850 [0.9826, 0.9869] / 0.9705 | grader 1 vs grader 2: 0.9859 [0.9850, 0.9868] / 0.9722.
  Extractor-to-grader agreement equals inter-grader agreement (as for the boundary errors). Supplementary to P1-E1c, as pre-stated.

RESULT P2-E4 head-effect CI (pre-registered: pooled over all 81 test images, image bootstrap; computed 2026-11-25 by code/stage_b/summarize_all.py):
  MA AUPR 3-seed ensembles, ctrl w0 0.518 -> PBR w0.5 0.528, diff +1.0 [-0.2, +2.3] (2000 resamples, seed 0). Per-fold: PBR higher in 5/5 folds
  (fold-mean 0.518 -> 0.538). The pooled CI includes 0: report as a consistent but small gain, not as significant.
## 2026-11-26 — P1-E1e (written before computing): total-thickness error of the Duke boundaries (thesis analysis only)
Gap: total thickness |diff| vs grader 1: ours LOSO 7.28 um, Chiu 2015 shipped outputs 5.6, grader 2 6.8. No training; Paper 1 and
the Stage A targets stay unchanged whatever the result (the OLIVES targets are built from the P1-E1c boundaries).
(1) Diagnostic of the P1-E1c LOSO boundaries: signed thickness error (bias), MAE in columns with / without grader-1 fluid.
(2) Thickness-aware LOSO selection: for each held-out subject, choose the (ILM config, BM config) pair and one thickness offset that
    minimise the mean thickness |error| vs grader 1 on the other 9 subjects (24 x 24 configs, offset = median signed residual);
    report held-out thickness error vs grader 1 AND grader 2 (grader 2 never used for selection) and the resulting ILM / BM errors.
Code: code/p1e1e_thickness.py -> results/P1-E1e_thickness.json.
RESULT P1-E1e: (1) P1-E1c boundaries, thickness |error| vs grader 1 7.23 um (columns with all configs finite; 7.28 in P1-E1c), bias +0.17 um
  (no systematic offset); fluid columns 7.72 vs no-fluid 6.96 um; vs grader 2 7.85 (bias +0.04). (2) Thickness-aware LOSO selection:
  7.17 um vs g1 (-0.06), 7.81 vs g2 (-0.04); ILM / BM unchanged (4.75 / 5.00). -> NOT a selection or bias problem. sqrt(4.77^2 + 5.01^2)
  = 6.92 um ~ observed 7.2: ILM and BM errors are nearly independent, so they add in quadrature; Chiu's two boundaries err together
  (larger boundary errors, smaller thickness error). A fix would need joint ILM-BM estimation (coupled graph search) = future work.
  Paper 1 and Stage A unchanged.

## 2026-12-01 — P1-E7 PRE-REGISTRATION (before any Messidor-2 FundusThick feature is computed): Messidor-2 DME, zero-shot
Question: does the OCT-supervised FundusThick network (Paper 1, frozen) carry DME signal on an independent colour-fundus set?
Labels: Messidor-2 adjudicated referable DME (Krause et al. 2018; "hard exudates within 1 DD"), gradable images only: 1,744 (151 DME).
Nothing is fitted, tuned or calibrated on Messidor-2.
Model / preprocessing: exactly P1-E6 / P3-E5 (v7 odf_ebrx 5 fold models via code/stage_a_dme/ft_channel.py, central 30 deg, intensity
matched to OLIVES IR), channel = RED (chosen in P1-E6 on IDRiD-train). Images are given to ft_channel.py through a symlink folder
with lower-case extensions (the script globs *.jp*g / *.png; Messidor-2 has 690 *.JPG); image content unchanged.
PRIMARY: AUROC(ft_cst, DME) with image bootstrap 95% CI (2000, seed 0).
SECONDARY: (a) logistic regression on the 8 ft features fitted on all 413 IDRiD-train images (DME >= 1), exactly as P1-E6, applied
unchanged; (b) GREEN channel ft_cst AUROC as a sensitivity check of the P1-E6 channel choice (reported, never used to choose).
Reading rule fixed now: AUROC CI lower bound > 0.5 = "DME signal transfers"; otherwise "no evidence of transfer". Reported either way.
Code: code/stage_a_dme/p1e7_messidor2_dme.py -> results/stage_a_dme/P1-E7_messidor2_dme.txt.
RESULT P1-E7 (read after the entry; results/stage_a_dme/P1-E7_messidor2_dme.txt): n 1744, DME 151.
  PRIMARY red ft_cst AUROC 0.655 [0.602, 0.709] -> CI lower bound > 0.5: DME signal transfers (weak). Same size as IDRiD test (0.656, n 103).
  (a) logistic 8 ft fitted on IDRiD-train: 0.669 [0.619, 0.717] (IDRiD test was 0.753). (b) green ft_cst 0.623 [0.578, 0.670].
  Mean predicted CST: DME 315.3 vs no DME 306.6 um. Caveat as P1-E6: Messidor-2 DME is exudate-defined, not thickness-defined.

## 2026-12-09 — P1-E8 PRE-REGISTRATION (before any OEFI FundusThick feature is computed): OEFI DME, zero-shot
Question: does the frozen OCT-supervised FundusThick network (colour -> IR-like, red) carry DME signal on an independent public set whose
DME labels are given per eye by retina specialists and are supported by OCT?
Data: OEFI (Hughes-Cano et al. 2024, Comput Biol Med 170:107979; github Traslational-Visual-Health-Laboratory/OCT-AND-EYE-FUNDUS-DATASET,
cloned 2026-12-09 to data/oefi/repo). 1,548 colour fundus images (1,174 patients), DME 1,053 / no DME 495. 414 eyes (217 patients) also have
a macular OCT B-scan; on these eyes the fundus and OCT DME labels agree in 414/414 (51 DME). Acquisition dates are not given.
Nothing is fitted, tuned or calibrated on OEFI. Model / preprocessing: exactly P1-E7 (v7 odf_ebrx 5 fold models, ft_channel.py, central 30 deg,
intensity matched to OLIVES IR), channel RED. Green is run only as a sensitivity check.
PRIMARY: the 414 OCT-paired eyes; eye score = mean ft_cst over that eye's fundus images; AUROC(eye score, eye DME), 95% CI by patient
bootstrap (2000, seed 0).
SECONDARY: (a) all 1,548 images, image-level AUROC(ft_cst, DME), patient bootstrap; (b) logistic on the 8 ft features fitted on the 413
IDRiD-train images exactly as P1-E6/E7, applied unchanged to the primary eyes (eye mean of probabilities); (c) green ft_cst on the primary eyes.
Reading rule fixed now: CI lower bound > 0.5 = "DME signal transfers"; otherwise "no evidence of transfer". Reported in thesis/Paper 1 either way.
Caveats fixed now: OEFI DME prevalence is high (68% of images); OCT is single B-scans without a micrometre scale, so no thickness agreement is
computed. Code: code/stage_a_dme/p1e8_oefi_dme.py -> results/stage_a_dme/P1-E8_oefi_dme.txt.
RESULT P1-E8 (read after the entry; results/stage_a_dme/P1-E8_oefi_dme.txt):
  PRIMARY 414 OCT-paired eyes (51 DME, 217 patients): red ft_cst AUROC 0.595 [0.497, 0.685] -> CI includes 0.5: NO EVIDENCE OF TRANSFER.
  (a) all 1,548 images: 0.435 [0.401, 0.469] (below chance). (b) logistic 8 ft: 0.573 [0.457, 0.681]. (c) green: 0.606 [0.519, 0.690].
  Mean predicted CST on primary eyes: DME 319.6 vs no DME 313.6 um. Reported as a negative external result; no post-hoc change is made.

## 2026-12-09 — P1-E9 PRE-REGISTRATION (second round, planned AFTER P1-E6/E7/E8 results were seen): colour -> IR preprocessing
Motivation: P1-E8 (OEFI) gave no evidence of transfer, and a DDR example showed that the image-centre crop is not centred on the fovea, while
the CST is read at the map centre. This is a follow-up round; IDRiD-test, Messidor-2 and OEFI were already scored once with the original
preprocessing, so these new test numbers are weaker evidence and will be labelled "second round" in the thesis/papers.
Model unchanged (v7 odf_ebrx 5 folds, red channel). Code: code/stage_a_dme/ft_variant.py (copy of ft_channel.py).
Candidates (4): crop {centre (original), fovea} x intensity {meanstd (original), hist}.
  fovea = darkest point of the blurred green channel within 0.3 retina diameters of the retina centre (fixed now; visually checked on 10
  IDRiD-train images only); the 30-degree crop is centred there. hist = quantile mapping to the pooled OLIVES IR reference intensities.
SELECTION (validation only): AUROC(ft_cst, DME grade >= 1) on the 413 IDRiD-train images. The candidate with the highest AUROC is chosen;
the original (centre, meanstd; 0.58 in P1-E6) wins ties within 0.005.
TEST (once, chosen candidate only, ft_cst AUROC): IDRiD-test (103), Messidor-2 (1,744 gradable, 151 DME), OEFI primary 414 eyes (51 DME),
same CIs as P1-E6/E7/E8. If the original wins selection, no test is re-run and the round is reported as "no better preprocessing found".
Reading rule: CI lower bound > 0.5 = transfer; the comparison with round 1 is descriptive only.
Code: code/stage_a_dme/p1e9_select.py, p1e9_test.py -> results/stage_a_dme/P1-E9_*.txt.
SELECTION P1-E9 (IDRiD-train 413, read after the entry; results/stage_a_dme/P1-E9_select.txt): centre/meanstd 0.575 (reproduces round 1
exactly), centre/hist 0.578, fovea/meanstd 0.618, fovea/hist 0.632 -> CHOSEN fovea + hist. Now tested once (code p1e9_test.py).
RESULT P1-E9 (read after the entry; results/stage_a_dme/P1-E9_test.txt), chosen fovea+hist vs round 1:
  IDRiD-test 0.566 [0.446, 0.676] (r1 0.656); Messidor-2 0.537 [0.485, 0.586] (r1 0.655); OEFI primary 0.548 [0.453, 0.645] (r1 0.595).
  -> No transfer on any test set; the validation gain (0.575 -> 0.632 on IDRiD-train) did not generalise. Round-1 preprocessing stays
  in the pipeline and in Stage C. Reported as a negative second round. (OEFI all-images 0.632 vs r1 0.435 is secondary, mixed.)

## 9 Dec 2026, post-hoc reporting (no new model fitting)
- P1 CST R^2 (1-SSE/SST), out of fold, calibrated CST, 759 visits, patient bootstrap 2000 seed 0: FundusThick (15) 0.574 [0.430, 0.671]; single 0.530; Ebrahimi single 0.488; DeepRT 0.179; FundusThick+ 0.625. Script stage_a/code/eval_r2_p1.py, output stage_a/results/R2_P1.md. For orientation vs Sukei 2024 (OLIVES fundus, hold-out, R^2 0.286); splits differ.
- Paper 1: DDR grading paragraph and table moved out (reported only in Paper 3); OEFI (P1-E8) and second round (P1-E9) added to the colour-transfer section.

## 2026-12-23 — REV PRE-REGISTRATION (supervisor paper reviews, 23 Dec; before any new result): Paper 1 (FundusThick) and Paper 2 (PoSh-Net)
All analyses are reported whatever the result. Test sets are not used for any choice; every choice below is fixed now or made on validation data.
Paper 1 (OLIVES, same 5 patient folds, out of fold; saved predictions unless marked GPU):
 P1-3 data audit: count OLIVES release files -> visits -> 3,038 index; duplicate check by exact hash of IR image and OCT volume; flow diagram.
 P1-5 average of the 12 token networks alone (no plain Ebrahimi members), same read-out; Table-4.9 metrics.
 P1-6 nested model: pooled and trial-stratified AUROC of the same nested model.
 P1-7 per trial (Prime, TREX-DME) for every Table-4.9 method: AUROC, Pearson r, MAE; patient bootstrap CIs.
 P1-8 baselines: constant median CST (exists) and mean training-fold target map for the map metrics.
 P1-9 thickened region: thresholds per ETDRS region = mean + 2 SD of the training-fold OCT targets of visits without ci-DME (fitted per fold);
      report Dice/AUPR and the all-thickened baseline Dice for both the 300 um rule and the per-region rule.
 P1-11 the same Mondrian (3 predicted-CST bins) conformal calibration applied to every uncertainty score (constant, FT spread, Ebrahimi seed spread, U).
 P1-13 U recomputed with the aleatoric term from the 12 networks that predict a variance only; central-disc sigma definition documented.
 P1-16 one visit per eye (first visit of each eye in time; if visit order is unavailable, numpy default_rng(0) choice): AUROC, r, MAE with CIs.
 P1-17 referral: patient-bootstrap CI of the difference in system sensitivity (U ranking vs CST ranking) at equal OCT burden.
 GPU: P1-2 label-free FundusThick (the 12 token networks retrained without the biomarker term, bm_w 0, all else equal) + its 15-network average;
      P1-15 separate the two changes: Ebrahimi + NLL/SSIM without biomarker head, and Ebrahimi MSE/SSIM + biomarker head (3 seeds x 5 folds);
      P1-14 Varadarajan classifier trained on all 3,038 visits with OCT-derived labels (target central CST >= 300 um), 5 folds;
      P1-10 resolution (base network at 448 x 448) and learning curve (25/50/75/100% of training patients, numpy default_rng(0) patient draw);
      P1-18 perturbation test of the final model on the test folds: shift +-10 px, rotation +-10 deg, Gaussian blur sigma 1/2, JPEG quality 30.
 P1-1: main tables stay on v1 targets (all methods share them); the abstract/conclusion claims are corrected to v1 accuracy; v2/v3 results already exist.
Paper 2 (pooled AUPR, paired image bootstrap 2000 seed 0; DDR 3 seeds per model; IDRiD CV one network per fold):
 P2-1 DDR with equal loss: Control and point-only retrained WITH the partial-label loss used by PoSh-Net (ddrpl recipe; seeds 0-2).
 P2-3 definition of the point-only model checked in code and stated; claims corrected.
 P2-4 four-model ablation under identical conditions (IDRiD 5-fold CV and DDR 3 seeds): Control, point tower (MA only), shape tower only, both.
 P2-6 averaging control: towers replaced by a second ordinary pixel head of similar size, same 0.5 averaging (IDRiD CV and DDR).
 P2-7 Control on the IDRiD official split (3 seeds) for Tables 2, 4, 5.
 P2-8 single-model mean +- SD over seeds, with and without flip TTA (IDRiD test).
 P2-9 PoSh-Net scored under the DDFU-Net protocol (whole image resized to 512) next to DDFU-Net; conclusion limited to complete pipelines.
 P2-10/16/21 lesion-level metrics on saved maps: lesion sensitivity vs false positives per image (FROC), count and size error, HD95, boundary F1;
      results by lesion size (connected-component area terciles of the reference); figure with masks vs reference, Control and DDFU-Net incl. failures.
 P2-11 SE: segmentation output and shape output scored separately; per-image SE of the Control.
 P2-12 per-image IoU/Dice for Control and DDFU-Net with the same code.
 P2-15 stop-gradient removed (IDRiD CV); blend weight, offset/radius and truncation distance tested on validation data only.
 P2-19 Holm correction over the 14 comparisons; seed variation where several seeds exist.
 P2-20 inference time, peak memory and FLOPs; towers on a second backbone (U-Net with EfficientNet-B0 encoder, IDRiD CV).
Code: code/review/rev_*.py; results: results/review/papers/. GPU work starts after R4c and runs one job at a time with OOM retry.
- 2026-12-23 17:10 REV P1 AMENDMENT (before any training): (a) the cached foundation-model tokens (cache/ir_tokens) no longer exist on disk,
  so the token networks cannot be retrained now; P1-2 is answered with the base network: P1-15 2x2 design on the Ebrahimi U-Net,
  loss {MSE+SSIM, NLL+SSIM} x biomarker head {off, on (bm_w 0.5)}, 3 seeds x 5 folds each, recipe of train_odf.py (60 epochs, patience 10).
  Existing runs reused: MSE/off = odf_ebr (+_s1, _s2); NLL/on seed 0 = odf_ebrx. New: rev_nll_nobm_s{0,1,2}, rev_mse_bm_s{0,1,2},
  odf_ebrx_s{1,2}. The label-free FundusThick answer = NLL/off (no biomarker labels; clinical CST only for the linear read-out) and the
  existing 15-seed Ebrahimi average (MSE/off). Token label-free networks are rebuilt later only if the token caches can be regenerated.
  (b) All Paper 1 networks keep the original 3,038-row index (no duplicate crosses folds), so new and old models are matched; every
  table is reported on all test visits AND on the de-duplicated test visits (193 duplicate pairs, one row kept, labelled row preferred).
- 2026-12-23 17:50 REV P1 token regeneration (user approved the downloads): OCTCube-IR base mm_octcube_ir.pt (HF zucksliu/OCTCubeM, 5.7 GB),
  OCTCubeM code (GitHub ZucksLiu/OCTCubeM), RETFound-Green statedict (GitHub justinengelmann/RETFound_Green v0.1), DINOv2-L (timm).
  Side dependencies in code/review/tokens/pydeps (einops, fairscale, ftfy, iopath, simplejson, flash-attn 2.7.4.post1 official wheel);
  stand-in only for model_backup (unused LongNet path). Caching scripts = path-fixed copies of the original ones (code/review/tokens).
  Acceptance rule (fixed now): the saved networks odf_ebrtok, odf_ebrtok_zs, odf_ebrtok_rfg, odf_ebrtok_dinol (seed 0) are re-run on the
  regenerated tokens for every test fold; the regenerated tokens are accepted only if the predicted central CST matches the saved
  test_cst within 1 um for at least 99% of visits. Only then are the 12 label-free token networks trained (bm_w 0, recipe unchanged).
- 2026-12-24 10:40 AMENDMENT (compute only): the machine went down 23 Dec 19:32 (no log entry; likely power loss or hard hang) and restarted 24 Dec 10:36. All queues restarted unchanged; to limit RAM, the P1 resolution/learning-curve queue now waits for the token queue, and the P2 queue waits for both. Finished runs are kept.

- 2026-12-24 13:20 RESULT REV P1-2 label-free FundusThick (read after the entries above; results/review/papers/REV_P1_LABELFREE.md;
  code/review/rev_p1_labelfree.py). Pipeline check: thesis FundusThick (15) reproduced exactly (0.943 / 0.757 / 29.8, n 759).
  Label-free FundusThick (15) = odf_ebr s0-2 + rev_tok_{f,zs,rfg,dinol}_nobm_s0-2: AUROC 0.942, r 0.754, MAE 29.5 um.
  Label-free - thesis (paired patient bootstrap 2000, seed 0): AUROC -0.001 [-0.009, +0.006], r -0.003 [-0.016, +0.012], MAE -0.35 [-1.23, +0.52] um.
  Reading: biomarker labels are not needed for the thickness / ci-DME result; equal within CI. Main model unchanged (no post-hoc switch);
  label-free row reported in Paper 1 as the answer to P1-2.
- 2026-12-24 ~14:30 RESULT REV P1-10 (results/review/papers/REV_P1_RESLC.md; code/review/rev_p1_reslc.py), FundusThick-Base seed 0, 759 labelled:
  224/100% (odf_ebrx) AUROC 0.908, r 0.681, MAE 33.5 | 448/100% 0.897, 0.716, 31.3 (dAUROC -0.011 [-0.045, +0.022], dMAE -2.2 [-5.9, +1.8]) |
  25% 0.870, 0.559, 35.2 (dAUROC -0.039 [-0.081, +0.001]) | 50% 0.919, 0.656, 33.8 | 75% 0.886, 0.616, 35.9. All CIs include 0; single seed.
  Reading: 448 px gives no clear gain over 224 px; 25% of the patients gives the lowest r and AUROC, the 50/75% points are within seed noise
  (non-monotone), so no plateau can be claimed. Reported as such; no model change.

## 2026-12-24 ~14:32 — REV P1 AMENDMENT (before computing): P1-6 nested selection rebuilt; P1-18 perturbation scope
P1-6: the code/predictions behind the thesis "nested" row (0.739 / 31.3 / 0.938) cannot be found on disk. The nested selection is therefore
rebuilt with a rule fixed now. Candidates (6, the main-table models): Ebrahimi single (odf_ebr), Ebrahimi 15 seeds, FundusThick-Base single
(odf_ebrx), FundusThick-OCT single (odf_ebrtok), FundusThick-Multi single (odf_ebrtok_multi), FundusThick (15). For each test fold k the
candidate with the highest Pearson r between calibrated CST and clinical CST on the labelled visits of the OTHER four folds (out-of-fold
predictions; fold k never used) is chosen, and its fold-k predictions are used. Ties (equal to 3 decimals): the simpler model (listed order).
Report: chosen model per fold; pooled AUROC, r, MAE; within-trial AUROC (Prime, TREX-DME); trial-stratified AUROC (visit-weighted mean of the
two within-trial AUROCs, as P1-7). The thesis nested row is replaced by this result in Paper 1 (labelled "nested selection, recomputed").
P1-18: perturbations are applied to the IR image only. The 12 token networks use tokens cached from clean images, so a fair perturbation needs
re-encoding through three foundation models; this is not done. Scope fixed now: the token-free members of FundusThick (15) = odf_ebr s0-2
(3 seeds x 5 folds, their own test folds), CST read-out and validation-fold calibration exactly as for the clean predictions; result =
average of the 3 seeds. Perturbations (fixed now): shift +10 px and -10 px (x and y), rotation +10 and -10 deg, Gaussian blur sigma 1 and 2,
JPEG quality 30. Report AUROC, r, MAE per perturbation vs clean; paired patient bootstrap (1000, seed 0) of the clean-minus-perturbed AUROC.
Code: code/review/rev_p1_nested.py, code/review/rev_p1_perturb.py -> results/review/papers/REV_P1_NESTED.md, REV_P1_PERTURB.md.
- 2026-12-24 ~14:50 RESULT REV P1-6 (REV_P1_NESTED.md): the nested rule chose FundusThick (15) in all 5 outer folds (it had the highest r on
  every set of four other folds), so the nested result equals the main model: pooled AUROC 0.943, r 0.757, MAE 29.8; Prime 0.902,
  TREX-DME 0.886, trial-stratified 0.900 (the paper's 0.899 is the same quantity, rounding). The old nested row (0.938) is replaced.
- 2026-12-24 ~14:50 RESULT REV P1-18 (REV_P1_PERTURB.md), odf_ebr s0-2, 759 labelled: clean (recomputed) AUROC 0.942, r 0.704, MAE 32.5.
  Shift +-10 px and rotation +-10 deg: AUROC change within [-0.007, +0.007], all CIs include 0. Blur sigma 1: -0.017 [-0.038, -0.001];
  blur sigma 2: -0.064 [-0.103, -0.031]; JPEG 30: -0.041 [-0.068, -0.021]. Reading: robust to small shifts/rotations; sensitive to blur and
  strong compression. Reproduction caveat: recomputed clean CST vs the stored October predictions differs (median |diff| 4.9 um, r 0.963;
  stored AUROC 0.941 / r 0.733 / MAE 30.5), same checkpoints and cache, attributed to library-version changes; all perturbation contrasts are
  computed against the recomputed clean predictions. Token networks not perturbed (amendment). Two OOM retries (shared GPU), batch 64 -> 16.
- 2026-12-24 ~15:57 CORRECTION REV P1-18: the first run read the CST with the fovea rule, but odf_ebr s0-2 use the centre rule chosen on
  validation (cst_rule). Rerun with the centre read-out reproduces the stored clean predictions exactly (max |diff| 0.6 um, r 1.000;
  AUROC 0.941, r 0.733, MAE 30.5). New result: shift +10/-10 px dAUROC -0.009 [-0.035, +0.014] / -0.019 [-0.049, +0.007] (MAE 35.5 / 41.3 um);
  rotation +-10 deg -0.000 / +0.006; blur 1 -0.012 [-0.031, +0.003]; blur 2 -0.057 [-0.097, -0.024]; JPEG 30 -0.038 [-0.066, -0.017].
  The earlier "library version" explanation is withdrawn. Old script kept as rev_p1_perturb_fovea_wrong.py.
- 2026-12-24 ~16:05 Paper 1 second revision after an independent check (main_before_rev1224b.tex backup): 172 eyes, OLIVES article counts, centre-rule perturbation, Base seed note, averaging claim narrowed (Ebrahimi 15 vs 1 seed AUROC +0.027 [0.010, 0.047]), cross-fitted selection wording, per-region figure (code/review/fig_p1_region.py), one-visit-per-eye within trials (rev_p1_extra2.py), definitions. 14 + 5 + 3 pages, 0 errors.
- 2026-12-24 16:15 NOTE on timestamps: eight entries of today (P1-10 result to the second Paper 1 revision) had been written with wrong
  clock times (14:45-20:30) by the assistant. They were corrected to the times implied by the file modification times of the outputs
  (REV_P1_RESLC.md 14:29, REV_P1_NESTED.md 14:38, REV_P1_U12.md 14:52, rev_p1_perturb_fovea_wrong.py 15:54, fig_p1_region.pdf 15:58,
  main_before_rev1224b.tex 15:59); "~" marks an approximate time. The order of entries is unchanged: the 14:32 amendment (P1-6 rule,
  P1-18 scope) was written before rev_p1_nested.py and rev_p1_perturb.py were run. Backup of the uncorrected file: ext/protocol_log_before_timefix_1224.md.

## 2026-12-24 16:13 — REV P1-1 PRE-REGISTRATION (before any run): all Paper 1 methods retrained on the refined v3 targets
Reason: supervisor point P1-1 (main tables on v1 targets, whose boundaries are not at grader level). Targets: stage_a_v3/cache/odf_targets.npz
(LOSO graph search; same rid order and folds as v1, checked). Trainers: stage_a/code/train_odf_v3rev.py and train_dme_cls_v3rev.py = the REV
trainers with only the target path and output folders (stage_a_v3/results/odf, checkpoints/odf) changed. Recipes exactly as the v1 runs
(arguments read from the v1 checkpoints). Runs (5 folds each): Ebrahimi MSE/SSIM seeds 3-14 (seeds 0-2 = existing v3_ebr*), the twelve token
networks with the biomarker term (f, zs, rfg, dinol x seeds 0-2; tags v3_ebrtok_*), FundusThick-Multi seed 0 (v3_multi), DeepRT (v3_deeprt),
the twelve label-free token networks (v3_lf_*), and the Varadarajan classifier with v3 OCT-derived labels (varadarajan_v3octlab). v3
FundusThick (15) = v3_ebr s0-2 + the 12 v3 token networks, read out and calibrated exactly as v1. Evaluation: the same tables as the paper
(within-trial main table, pooled table, map table, uncertainty table), same scripts with the v3 folder. Decision rule fixed now: if all runs
finish, the main tables of Paper 1 are reported on v3 for every method and the v1 tables move to the supplement, WHATEVER the result (the
change is made because the targets are better validated, not because of the model results). If not all runs finish, v1 stays and v3 is a
sensitivity analysis. Queue: run_rev_v3.sh, starts after R4c (R4CALLDONE), two workers, 7 GB RAM cap per run, up to 3 retries.
- 2026-12-24 16:36 REV P1-1 v3 retraining started now instead of after R4c (user request); REV P2 queue paused (rev2ctl_f2_s0 and rev2ctl_f3_s0 stopped mid-run, resumable from latest.pt) and chained to resume after REVV3DONE (run_rev_v3_now.sh). R4c continues in parallel.
- 2026-12-24 16:58 FairVision DR feasibility notes (data inspection on the Training split only; no model was run and no test file was opened):
  npz = oct_bscans (128 B-scans, 200 depth, 200 width) + slo_fundus 200x200 (resized from 512x664 JPEG); label = severe NPDR/PDR vs other (no DME);
  test split 3,000 patients (261 vision-threatening). 24/24 sampled cubes macular, but optic-disc cubes exist (1 of 4 first files). SLO wide field;
  template matching of the OCT en-face into the SLO gave a consistent box (~114x140 px at x 43-45, y 24-39) in 6/8 good images; poor-quality SLOs fail.
  v1 extractor: ILM plausible, BM wrong on this device/resolution (needs tuning on Training). Axial scale not given. Decision: deferred until after
  thesis Section 4.5.1 (user); a full pre-registration will be written before any FairVision prediction is computed.

## 2026-12-24 17:28 — REV P1-EXT PRE-REGISTRATION (before any FairVision prediction): external validation on Harvard FairVision DR
Data: FairVision DR (Luo 2023/2026; CC BY-NC-ND 4.0, research only), one SLO image (200x200) and one OCT cube (128 B-scans x 200 x 200) per
patient. Splits as released: Training 6,000 (used only for the feasibility choices below, already made: no model was run on it), Validation
1,000 (used once to choose the SLO intensity preprocessing), Test 3,000 (scored ONCE). No model is trained or fine-tuned on FairVision.
Fixed now (from the Training-split inspection, protocol entries of today):
 - Geometry: the OCT cube occupies a fixed box of the SLO (median of 300 Training registrations: w 114, h 138, x 43, y 31 px; IQR +-2 px);
   the same box is used for every image, no per-image registration. SLO crop centred on the box, sized so that the box covers 37/56 of the
   crop in both axes (the OLIVES cube box), edge-padded where needed, resized to 224x224, grey replicated to 3 channels.
 - Reference thickness: every B-scan resized to 496x504, ILM/BM = the v1 rule with the RPE search limited to ILM+20..ILM+200 px and lateral
   smoothing sigma (3, 10), cleaned, then the v3 graph-search refinement (refine_v3, unchanged). Thickness in px at the 496-row scale (no um
   claim: the axial scale is not given). Map 128 x 126 -> resampled to the 37 x 37 cube-box cells of the 56-grid. Central thickness = mean in
   the central disc of radius 3 cells (as cst_centre for the predictions).
 - Exclusions (applied identically to all methods): SLO mean grey < 10 (8.7% of 300 Training images); OCT maps with > 15% invalid cells.
   Counts reported.
 - Models: every Paper 1 thickness model (DeepRT, Ebrahimi single, Ebrahimi 15 seeds, FundusThick-Multi, FundusThick (15), label-free
   FundusThick (15)); each network = mean of its five fold models; tokens computed for the FairVision crops with the same encoders. Both the v1
   and the v3-target model sets are scored; the PRIMARY set is the one the P1-1 rule makes the main set (v3 if all v3 runs finish).
 - Intensity preprocessing (two candidates: none / mean-SD matching to the OLIVES IR images), chosen on Validation by the primary metric of
   FundusThick (15), then fixed for all models; ties within 0.01 keep "none".
PRIMARY metric: Pearson r between predicted central thickness (uncalibrated read-out) and OCT-derived central thickness (px), FundusThick (15),
Test, with a bootstrap 95% CI (2000, seed 0; one image per patient). Reading rule: CI lower bound > 0.3 = "thickness information transfers".
SECONDARY: Spearman rho; map-level r (cells inside the box, per image then averaged); AUROC for OCT-thick eyes (top 10% of OCT central
thickness, threshold set on Validation); AUROC for vision-threatening DR (severe NPDR/PDR; indirect); all methods compared with paired bootstrap.
No um error is reported. Code: code/fairvision/ -> results/fairvision/. Reported whatever the result.
- 2026-12-24 17:29 REV P1-EXT reference extraction started (fv_extract.py, Validation + Test, 6 CPU workers, 8 GB cap); no model run.
- 2026-12-24 17:33 REV P1-EXT chain started (run_fv_chain.sh): extraction with 12 workers; tokens, Validation choice (fv_choose.py, rule as pre-registered), Test inference v1 then v3. Test metrics not computed yet.
- 2026-12-24 19:03 machine restarted three times by orderly shutdowns (18:46, 18:52, 18:55; journal shows shutdown.target, no OOM). Restarted R4c, REV v3 queue (+P2 chain), FairVision extraction (12 workers) and chain; all resume from finished outputs.
- 2026-12-24 21:21 REV P1-EXT Test scoring (v1 set) started with code/fairvision/fv_eval.py, written to the pre-registration. Implementation details fixed before reading any Test metric: vision-threatening label from data_summary_dr.csv column 'dr' (261 of 3,000 test; the npz dr_class has 3 levels and is not used); map r on the 37x37 box cells (56-grid rows/cols 10-46); paired bootstrap shares resamples across methods. v3 set scored once after REVV3DONE.
- 2026-12-24 21:22 REV P1-EXT Test result (v1 set, scored once): n=2,775 of 3,000 (222 dark SLO, 3 invalid OCT). PRIMARY FundusThick (15) r 0.132 [0.088, 0.176] -> rule NOT met (thickness information does not transfer to FairVision). Spearman 0.085; map r 0.372; AUROC OCT-thick 0.672 [0.636, 0.707]; AUROC VT-DR 0.580. Ebrahimi single/15 and token nets similar (r diffs within +-0.02); DeepRT r -0.03. Reported as a negative external result. Details: code/review/REV_P1_EXT_v1.md, results/fairvision/test_eval_v1.json.
- 2026-12-24 22:06 P1 reference audit: all 44 cited entries checked against Crossref (DOI/title/year/volume/pages). Fixes: TRIPOD+AI full author list (no et al.), OCTCube updated from arXiv to Nature Biomedical Engineering 2026, article numbers added (Engelmann, Wong), uncited Lopukhova entry removed. Added verified recent work: Takahashi 2026 Sci Rep, Ohn 2026 Life, Bressler 2025 Ophthalmol Sci; FairVision TPAMI 2026 added to bib for the external section. Text only; no result changed.

### 2026-12-25 02:08 REV P1-EXT FairVision Test v3: scoring start (once)
REVV3DONE and FVV3DONE reached (02:02). Before scoring, implementation only: fv_eval.py maps the v1 tag names to the v3 inference tags (odf_ebrtok -> v3_ebrtok_f, odf_* -> v3_*, rev_tok_{e}_nobm_s{s} -> v3_lf_{e}_s{s}) and asserts every member exists; method labels renamed to the final naming (FundusThick = 15-network average). Exclusions, threshold (choice.json), metrics, bootstrap and rule unchanged. v3 is primary as pre-registered.

### 2026-12-25 02:08 RESULT REV P1-EXT FairVision Test v3 (scored once; results/fairvision/test_eval_v3.json, code/review/REV_P1_EXT_v3.md)
PRIMARY FundusThick r 0.121 [0.074, 0.165]: rule (lower bound > 0.3) NOT met; thickness information does not transfer to the unseen device/protocol. AUROC OCT-thick 0.660 [0.624, 0.696], VT-DR 0.559, map r 0.393. DeepRT r -0.022 (AUROC 0.514). Ebrahimi seed average r 0.107 (diff -0.014 [-0.029, 0.000]); single network 0.117; token networks only 0.122; without biomarker labels 0.102 (diff -0.019 [-0.028, -0.011]). v3 close to v1 (FT r 0.132). Reported as is; main model unchanged.

### 2026-12-25 02:13 REV P1-1 v3 evaluation start (OLIVES)
All 190 v3 runs finished (REVV3DONE). code/review/rev_p1_v3_eval.py: same read-out as the paper (per-network validation-fold calibration, centre rule, 759 labelled visits), every method on v1 and v3, paired patient bootstrap 2000 seed 0 (resamples with both classes in each trial). As pre-registered, the main tables move to v3 whatever the result; v1 goes to the supplement.

### 2026-12-25 02:17 RESULT REV P1-1 v3 (results/review/papers/REV_P1_V3.md)
v1 reproduces the paper (FundusThick 0.943 / 0.757 / 29.8). v3 FundusThick: pooled AUROC 0.938, trial-stratified 0.891, r 0.767, MAE 29.4 um. v3 - v1: AUROC -0.005 [-0.018, 0.005], r +0.010 [-0.002, 0.023], MAE -0.40 [-1.76, 0.89] (all within CI). v3 without biomarker labels: AUROC 0.946, r 0.778, MAE 28.0 (vs FundusThick dAUROC -0.008 [-0.016, -0.001], dMAE +1.47 [0.06, 3.08] in its favour). Main model unchanged (no post-hoc switch); reported as is. Main tables move to v3 as pre-registered.

### 2026-12-25 02:33 REV P1-1 v3 main tables
code/review/rev_p1_v3_tables.py (+ rev_p1_cpu2_maps.py): same code paths as the paper (cst_oof calibration, eval_odf_plus.hybrid_plus for FundusThick+, map metrics of rev_p1_cpu2, maps scored against the refined v3 targets for v3). Run on v1 first: reproduces the paper tables exactly (FundusThick 0.943/0.757/29.8; FundusThick+ r 0.791; map MAE 34.8). Then v3.

### 2026-12-25 02:37 RESULT REV P1-1 v3 main tables (results/review/papers/P1_TABLES_v3.json; v1 = P1_TABLES_v1.json)
v3: FundusThick pooled 0.938, stratified 0.891, r 0.767, MAE 29.4, ICC 0.740; map MAE 31.1 (v1 34.8; maps scored against v3 targets). Ebrahimi seed average 0.944/0.908/0.749/28.8. Varadarajan OCT-derived labels 0.903 (strat 0.904). FundusThick+ 0.910/0.890, r 0.771, MAE 32.5 (lower than on v1: 0.939, 27.8). DeepRT 0.803. Reported as is; main tables move to v3, v1 to the supplement.

### 2026-12-25 02:55 P1 finalized (writing)
Main tables 2-4 on v3 (rev_p1_v3_tables.py), v1 tables to Supplementary S3-S5; Table 5 FairVision (test_eval_v3.json); Table 6 variants (v3); ROC/scatter redrawn on v3 (rev_p1_v3_figs.py); architecture box label "Automatic ILM-BM Segmentation" (PyMuPDF; originals *_before_auto1225.pdf); abstract, methods 3.2/3.9, results 4.2-4.5/4.9, discussion, limitations, conclusion, highlights, response letter updated. main 15 p, supplement 8 p, 0 errors. Main model unchanged.

### 2026-12-25 03:27 Thesis v8: revised P1 integrated
Stage A tables on v3 (ext1, new within-trial table, pooled table, variants), FairVision subsection + table, design analyses (2x2, resolution/learning curve, perturbation) with tables, v3 retraining text, methods (v3 statement, FairVision dataset row and protocol), abstract, cohort section, conclusion and limitation updated; ROC/scatter figures v3; architecture box renamed. 102 pages, 0 errors; template md5 unchanged. Backups thesis/final/src/*_before_p1v3.tex.

### 2026-12-25 10:48 GitHub repos made public (user request)
fundusthick, posh-net, cuanet-grading: draft manuscripts (paper/) removed, figure/table scripts kept in tools/figures, READMEs updated to final results and wording; commits by Sohaib Sulman only (no co-author lines); visibility set to public. Hugging Face repos unchanged (private). P1 manuscript frozen as sent to the supervisor on 25 Dec.

