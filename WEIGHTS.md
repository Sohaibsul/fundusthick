# Weights (sohaibsulman/fundusthick, private Hugging Face model repository)

https://huggingface.co/sohaibsulman/fundusthick

Weights only (optimizer states removed), PyTorch `torch.load(path, map_location="cpu")` -> state dict (`*.pt`), or a folder for the aligned encoder.

Download everything: `huggingface-cli download sohaibsulman/fundusthick --local-dir weights/` (log in first; the repository is private).

| File | What it is |
|---|---|
| `fundusthick/odf_ebr_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_s1_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_s1_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_s1_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_s1_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_s1_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_s2_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_s2_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_s2_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_s2_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebr_s2_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_s1_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_s1_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_s1_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_s1_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_s1_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_s2_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_s2_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_s2_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_s2_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_s2_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_s1_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_s1_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_s1_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_s1_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_s1_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_s2_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_s2_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_s2_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_s2_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_zs_s2_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_s1_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_s1_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_s1_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_s1_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_s1_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_s2_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_s2_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_s2_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_s2_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_rfg_s2_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_s1_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_s1_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_s1_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_s1_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_s1_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_s2_fold0.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_s2_fold1.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_s2_fold2.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_s2_fold3.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick/odf_ebrtok_dinol_s2_fold4.pt` | FundusThick network (token source x seed x fold); FundusThick averages the 15 networks of a fold |
| `fundusthick_base/odf_ebrx_fold0.pt` | FundusThick-Base (no tokens), used for the colour transfer and in Paper 3 |
| `oct_ir_alignment/vam_fold0` | OCT-IR aligned token encoder (OCTCube-IR) per fold |
| `reproductions/deeprt/odf_deeprt_fold0.pt` | reproduced DeepRT (Holmberg 2020) |
| `reproductions/varadarajan/varadarajan_fold0.pt` | reproduced Varadarajan 2020 classifier |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s3_fold0.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s4_fold0.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s5_fold0.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s6_fold0.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s7_fold0.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s8_fold0.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s9_fold0.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s10_fold0.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s11_fold0.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s12_fold0.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s13_fold0.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s14_fold0.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `fundusthick_base/odf_ebrx_fold1.pt` | FundusThick-Base (no tokens), used for the colour transfer and in Paper 3 |
| `oct_ir_alignment/vam_fold1` | OCT-IR aligned token encoder (OCTCube-IR) per fold |
| `reproductions/deeprt/odf_deeprt_fold1.pt` | reproduced DeepRT (Holmberg 2020) |
| `reproductions/varadarajan/varadarajan_fold1.pt` | reproduced Varadarajan 2020 classifier |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s3_fold1.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s4_fold1.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s5_fold1.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s6_fold1.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s7_fold1.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s8_fold1.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s9_fold1.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s10_fold1.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s11_fold1.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s12_fold1.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s13_fold1.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s14_fold1.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `fundusthick_base/odf_ebrx_fold2.pt` | FundusThick-Base (no tokens), used for the colour transfer and in Paper 3 |
| `oct_ir_alignment/vam_fold2` | OCT-IR aligned token encoder (OCTCube-IR) per fold |
| `reproductions/deeprt/odf_deeprt_fold2.pt` | reproduced DeepRT (Holmberg 2020) |
| `reproductions/varadarajan/varadarajan_fold2.pt` | reproduced Varadarajan 2020 classifier |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s3_fold2.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s4_fold2.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s5_fold2.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s6_fold2.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s7_fold2.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s8_fold2.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s9_fold2.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s10_fold2.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s11_fold2.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s12_fold2.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s13_fold2.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s14_fold2.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `fundusthick_base/odf_ebrx_fold3.pt` | FundusThick-Base (no tokens), used for the colour transfer and in Paper 3 |
| `oct_ir_alignment/vam_fold3` | OCT-IR aligned token encoder (OCTCube-IR) per fold |
| `reproductions/deeprt/odf_deeprt_fold3.pt` | reproduced DeepRT (Holmberg 2020) |
| `reproductions/varadarajan/varadarajan_fold3.pt` | reproduced Varadarajan 2020 classifier |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s3_fold3.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s4_fold3.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s5_fold3.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s6_fold3.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s7_fold3.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s8_fold3.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s9_fold3.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s10_fold3.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s11_fold3.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s12_fold3.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s13_fold3.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s14_fold3.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `fundusthick_base/odf_ebrx_fold4.pt` | FundusThick-Base (no tokens), used for the colour transfer and in Paper 3 |
| `oct_ir_alignment/vam_fold4` | OCT-IR aligned token encoder (OCTCube-IR) per fold |
| `reproductions/deeprt/odf_deeprt_fold4.pt` | reproduced DeepRT (Holmberg 2020) |
| `reproductions/varadarajan/varadarajan_fold4.pt` | reproduced Varadarajan 2020 classifier |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s3_fold4.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s4_fold4.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s5_fold4.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s6_fold4.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s7_fold4.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s8_fold4.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s9_fold4.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s10_fold4.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s11_fold4.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s12_fold4.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s13_fold4.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
| `reproductions/ebrahimi_seed_ensemble/odf_ebr_s14_fold4.pt` | reproduced Ebrahimi 2026 U-Net, extra seeds of the equal-size seed ensemble |
