# FundusThick: OCT-supervised retinal thickness and DME from near-infrared fundus images

> Code, results and protocol of the paper *Macular Thickness and Centre-Involving Diabetic Macular Edema from Infrared Fundus Images: A Controlled Benchmark of OCT-Supervised Methods on Public Data* (Sohaib Sulman, Akhtar Jamil, Muhammad Atif Saeed, Alaa Ali Hameed, Roland Aydin).

## What this repository is
FundusThick learns, from paired **near-infrared (IR) fundus images and OCT volumes**, to predict from the IR image alone:
a macular **thickness map** (56 x 56 cells), its **uncertainty** (heteroscedastic head), the **central subfield thickness (CST)**,
**centre-involving DME** (CST >= 300 um) and **nine OCT biomarkers** (line-pooled B-scan heads). OCT is used **only to build the
training targets**; no manual label is used for training.

Main results (OLIVES, 87 patients, 759 visits with clinical CST, patient-level 5-fold, out of fold, refined v3 targets):
automatic OCT boundaries match a second human grader on Duke DME (4.8 / 5.0 um vs 4.9 um); ci-DME trial-stratified AUROC 0.891
(pooled 0.938), CST r 0.767, MAE 29.4 um; biomarker AUROCs 0.80-0.89; for OCT referral the uncertainty is not better than the
predicted thickness. A seed average of the strongest baseline, trained under the same protocol, is as accurate as FundusThick.
On an unseen external cohort (FairVision DR) the thickness did not transfer (r 0.12).

## Repository layout
| Folder | Content |
|---|---|
| `src/data/` | automatic OCT thickness targets (`build_targets.py`, `oct_thickness.py`), OLIVES index, IR-OCT box registration, DME label checks |
| `src/target_validation/` | validation of the automatic ILM/BM boundaries on Duke DME (graph search, U-Net, leave-one-subject-out) |
| `src/tokens/` | caching of frozen foundation-model tokens (RETFound-Green, DINOv2-L, OCTCube) and the OCT-IR aligned encoder (`oct_alignment/`) |
| `src/train/` | `train_odf.py`: FundusThick training (`--arch`, `--enc` token source, `--loss` heteroscedastic, biomarker heads); `train_dme_cls.py` |
| `src/eval/` | out-of-fold evaluation: maps, CST, ci-DME, biomarkers, uncertainty, conformal intervals, referral, seeds |
| `src/colour_transfer/` | exploratory transfer to colour photographs (red/green channel, crop-statistics control, Messidor-2 DME, OEFI with paired OCT, second preprocessing round); results in `results/colour_transfer/` |
| `reproductions/` | evaluation of the three published methods trained under the same protocol (DeepRT, Ebrahimi U-Net, Varadarajan classifier; they are trained with `src/train/train_odf.py --arch ...`) |
| `tools/figures/` | Figure and table scripts of the paper (the manuscript is added after publication) |
| `results/` | summary tables written by the evaluation scripts (`METRICS_P1.md`, `ODF_SUMMARY*.md`, `UNCERT_SUMMARY.md`, ...) |
| `docs/` | `protocol_log.md` (dated pre-registration of every experiment), `PATHS.md` (absolute paths used by the scripts) |

Every code folder has a `FILES.md` with one line per script taken from the script's own header.

## How to reproduce
1. **Environment:** `pip install -r requirements.txt` (Python 3.12, PyTorch 2.5.1, CUDA 12.1).
2. **Data:** download the datasets listed below. Then point the scripts to your folders:
   `python tools/set_paths.py --map /mnt/cuanet/folder2/disk2=/your/root --map /media/sohaibsuleman/disk2=/your/root --map ~/Desktop/CUA-Net=/your/root/CUA-Net`
   (`docs/PATHS.md` lists every absolute path the scripts use.)
3. **Targets:** `python src/data/build_targets.py` builds the 56 x 56 OCT thickness target of every visit (no clinical label).
   Validate the boundaries on Duke DME with the scripts in `src/target_validation/` (`p1e1_*.py`).
4. **Tokens (optional design option):** cache the frozen tokens with `src/tokens/cache_ir_tokens.py` / `cache_fm_tokens.py`.
5. **Train:** `python src/train/train_odf.py --arch ebrtok --enc f|zs|rfg|dinol --loss nll ...` (token variants) or `--arch ebrahimi` (no tokens), once per fold and seed
   (see the argument list at the top of the script and the commands recorded in `docs/protocol.md`).
   **FundusThick** (the reported model) averages, in each fold, the predictions of 15 networks: 5 token sources (`odf_ebr`, `odf_ebrtok`, `odf_ebrtok_zs`, `odf_ebrtok_rfg`, `odf_ebrtok_dinol`) x 3 seeds.
6. **Evaluate:** `python src/eval/eval_odf.py <tags>` (main table), `src/eval/eval_metrics_p1.py` (extended metrics),
   `src/eval/eval_uncert.py` (uncertainty, conformal intervals, referral), `reproductions/eval_baselines.py` (published methods).
7. **Without training:** download the weights below and run the evaluation scripts directly on them.

`src/data/splits/olives_duplicate_groups.csv`: the 193 exact duplicate pairs (identical IR image and OCT volume) of the index, as row ids (`rid`) and group number; no pair crosses the patient folds.

## Revision code (`src/revision/`)
| Folder | Content |
|---|---|
| `common/` | shared helpers: calibrated CST read-out, map metrics |
| `audit/` | index flow, exact-duplicate check, de-duplicated re-evaluation |
| `design/` | 2x2 loss / biomarker-head design, token regeneration, resolution and learning curve |
| `analyses/` | version without biomarker labels, within-trial results, cross-fitted selection, uncertainty |
| `robustness/` | image perturbation test |
| `v3_targets/` | retraining of all methods on the refined (v3) targets |
| `v3_eval/` | main tables, paired comparisons and figures on v3 |
| `external_fairvision/` | pre-registered external test on FairVision DR (scored once, no training) |

Scripts use the absolute data paths of the original machine; set them at the top of each script. Results are in `results/revision/`.

## Reproductions of published methods
`reproductions/` trains three published thickness / DME methods under the same protocol on the **same patient folds** as FundusThick:
DeepRT (Holmberg, Nat. Mach. Intell. 2020, doi:10.1038/s42256-020-00247-1), the IR U-Net of Ebrahimi
(J. Pers. Med. 2026, doi:10.3390/jpm16070361; also trained with 15 seeds for the seed average) and the classifier of
Varadarajan (Nat. Commun. 2020, doi:10.1038/s41467-019-13922-8). They are trained with `src/train/train_odf.py --arch deeprt | ebrahimi`
and `src/train/train_dme_cls.py` (classifier) and evaluated with `reproductions/eval_baselines.py`; their weights are in `reproductions/` of the HF repository.

## Datasets (public; download from the official sources described in these papers)
- OLIVES (Prabhushankar, NeurIPS 2022 Datasets and Benchmarks): Spectralis IR images + OCT volumes, Prime and TREX-DME trials
- Duke DME dataset (Chiu, Biomed. Opt. Express 2015, doi:10.1364/BOE.6.001172): 110 B-scans with two graders
- IDRiD (Porwal, Data 2018, doi:10.3390/data3030025): A. Segmentation (81 images) and B. Disease Grading
- Messidor-2 (Decenciere, Image Anal. Stereol. 2014, doi:10.5566/ias.1155) with the adjudicated grades of Krause (Ophthalmology 2018, doi:10.1016/j.ophtha.2018.01.034)
- OEFI (Hughes-Cano, Comput. Biol. Med. 2024, doi:10.1016/j.compbiomed.2024.107979): colour photographs and OCT B-scans of the same eyes (exploratory colour test only)

## Data splits

The exact OLIVES patient folds used in every experiment are in `src/data/splits/`:

- `olives_index.csv`: the first index of the public OLIVES data, with the patient-level fold (`fold`, 0 to 4) of every visit.
- `olives_index_v2.csv`: the cleaned index used in the paper (3,038 eye visits of 87 patients). It is built from `olives_index.csv` by `src/data/olives_index_v2.py` and keeps every patient in its fold. Test fold k is validated on fold k+1 and trained on the other three.

The column `fundus_path` is relative to the data folder (for example `olives/extracted/...`). Set the data folder with `tools/set_paths.py`.

## Trained weights
All final weights (and the weights of the reproduced methods) are in the private Hugging Face model repository
**[sohaibsulman/fundusthick](https://huggingface.co/sohaibsulman/fundusthick)**. The full list with one line per file is in [`WEIGHTS.md`](WEIGHTS.md).

## Protocol
Every experiment was registered in `docs/protocol.md` (dated entry: data, model, metric and decision rule) **before** its test
result was read; choices were made on validation data only, test sets were scored once, and results are reported whatever their sign.
Paired bootstrap (2,000 resamples, seed 0); a 95 % interval that excludes zero is called significant.

## Notes
- Research code: each script is one experiment and records its purpose, inputs and outputs in its header (see `FILES.md` in each folder).
- Absolute paths: see `docs/PATHS.md` and `tools/set_paths.py`.
- Status: research code accompanying the papers; all rights reserved.

## Contact
Sohaib Sulman, Department of Data Science and Artificial Intelligence, National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan. Email: i248068@isb.nu.edu.pk
