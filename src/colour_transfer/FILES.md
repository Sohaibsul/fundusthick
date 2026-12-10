# Files in `src/colour_transfer/`

| File | What it does (from its header) |
|---|---|
| `crop_stats.py` | Control for A31 item 1: 8 plain statistics of the same IR-like macular crop (no OCT learning). usage: crop_stats.py out.csv dirs... |
| `ft_channel.py` | Phase 31, OCT transfer: run the OCT-supervised FundusThick network (odf_ebrx: Ebrahimi U-Net + heteroscedastic + line-pooled biomarker heads, 5 fold models, no tokens) on DDR colour images made IR-like (central 2/3 of the field = 30 of 45 degrees, green channel, intensity matched to OLIVES IR). Writes per-image features. usage: ft_ddr.py ckpt_dir olives_u8_dir out.csv img_dir [img_dir ...] |
| `ft_ddr.py` | Phase 31, OCT transfer: run the OCT-supervised FundusThick network (odf_ebrx: Ebrahimi U-Net + heteroscedastic + line-pooled biomarker heads, 5 fold models, no tokens) on DDR colour images made IR-like (central 2/3 of the field = 30 of 45 degrees, green channel, intensity matched to OLIVES IR). Writes per-image features. usage: ft_ddr.py ckpt_dir olives_u8_dir out.csv img_dir [img_dir ...] |
| `oct_vs_crop.py` | Does OCT-derived learning add beyond plain crop statistics? M2+crop vs M2+crop+OCT, paired bootstrap, leakage-free test. |
| `p1e7_messidor2_dme.py` | P1-E7 scorer (protocol_log 2026-12-01): Messidor-2 referable DME, zero-shot, FundusThick (red) features. Nothing fitted on Messidor-2. |
| `score_dme.py` | P1-E6 scorer (rules in protocol_log.md). |
| `stagec_extra.py` | Paper 2 extra Stage C tables from saved predictions (v11 headline: image cnnv10_ens2 + evidence v8ens6). Reproduces ablation_c.py fitting (fusion_v6 helpers, copied) and reports, on the official DDR test (3759) and leakage-free (3630): per-grade sensitivity / precision / F1, confusion matrices, macro-F1, ECE, AURC, referral at several coverages, referable AUROC, bootstrap CIs. Read-only on the pro |
| `p1e8_oefi_dme.py` | P1-E8 scorer (protocol_log 2026-12-09): OEFI DME, zero-shot, FundusThick (red) features. Primary test on the 414 eyes with colour and OCT, patient bootstrap. Nothing fitted on OEFI. |
| `ft_variant.py` | P1-E9: copy of `ft_channel.py` (red) with `FT_CROP` = centre (original) or fovea and `FT_NORM` = meanstd (original) or hist. Model, checkpoints and feature read-out unchanged. |
| `p1e9_select.py` | P1-E9 selection of the preprocessing variant on IDRiD-train only. |
| `p1e9_test.py` | P1-E9 test: chosen fovea + histogram variant, scored once on IDRiD-test, Messidor-2 and OEFI. |
