# Participant-level evaluation of MRI dementia-severity classifiers (OASIS-1, OASIS-2)

Code, configurations, cohort and fold manifests, and result files for the paper
"Participant-Level Evaluation of MRI Dementia Severity Classifiers: Resolution Limits, Sex-Dependent Performance,
and External Validation of a Mixture-of-Experts Vision Transformer" (IEEE Access, under review).

## Data
OASIS-1 (cross-sectional) and OASIS-2 (longitudinal) are available from https://sites.wustl.edu/oasisbrains/ to users
who accept the OASIS data-use terms. This repository contains no OASIS images and no OASIS labels or demographics.
Manifests list participant identifiers, folds and slice positions only. Prediction files of the OASIS-1 and OASIS-2
analyses list participant identifiers and model outputs. After downloading the OASIS spreadsheets into `data/meta/`,
`python scripts/attach_labels.py` writes the CDR class labels back into these files, and every analysis script then
runs unchanged. The community slice set used in Section IV-I is the Kaggle redistribution
`sohamkatlariwala/oasis-alzheimer-preprocessed-224x224`.

**OASIS-1 and OASIS-2 share participants.** The two releases use different identifiers, but `src/oasis2_overlap.py`
matched 116 of the 150 OASIS-2 participants (first visits) to participants of the 198-person OASIS-1 cohort used here,
many through the identical acquisition. `results_ra1/oasis2_overlap.json` lists the matched identifiers, and
`src/external_ra1.py` excludes them, which leaves 34 independent OASIS-2 participants. Anyone who trains on OASIS-1 and
tests on OASIS-2 should apply the same exclusion.

## Layout
| Path | Content |
|---|---|
| `src/data_cv.py` | cohort (age >= 60, CDR-labelled), participant-disjoint folds, leakage assertions |
| `src/prep_oasis_official.py`, `src/prep_oasis1_volumes.py` | slices and volumes from the released OASIS-1 atlas-space images |
| `src/prep_oasis2_raw.py`, `src/prep_t88_ours.py`, `src/prep_qc_ra1.py` | re-implemented atlas-space pipeline (OASIS-2 and raw OASIS-1), registration QC |
| `src/oasis2_overlap.py` | image-based OASIS-1 / OASIS-2 participant-overlap check |
| `src/model.py`, `src/backbones.py` | GH-MoE ViT, Hybrid, ablations and baselines |
| `src/train_cv.py`, `src/train_ra1.py`, `src/train_vol3d.py` | training: slice models; CORAL heads, attention MIL, full-cohort models; 3-D CNN |
| `src/external_ra1.py` | OASIS-2 inference and pipeline-shift inference |
| `src/moe_probe_ra1.py` | routing interventions, expert similarity (CKA), sparse Top-2 dispatch and timing |
| `src/baselines_ra1.py` | voxel and morphometric baselines with saved predictions |
| `src/analyze_cv.py`, `src/analyze_r5_stats.py`, `src/analyze_ra1.py` | statistics: paired participant bootstrap, Holm families F1–F6, TOST, resolution, AUC registry, ordinal, aggregation, sex, external |
| `src/make_ra1_figures.py` | figures of the paper |
| `repro/` | configuration, manifests, dependency lockfile, command order of the earlier analyses (`COMMANDS.md`) |
| `results_cv/`, `results_r5/`, `results_ra1/` | predictions (`*_preds.npz`) and result files (`*.json`) from which every number of the paper is computed |
| `slurm/` | cluster job scripts and job lists |

## Reproducing the revision analyses
```
# environment: Python 3.12; torch 2.12, timm 1.0.27, antspyx 0.6.3, nibabel 5.5, numpy 2.2, pandas 2.3,
# scikit-learn 1.7, scipy 1.15, statsmodels 0.14 (earlier analyses: repro/requirements-lock.txt)
python src/prep_oasis_official.py; python src/prep_oasis1_volumes.py      # released OASIS-1 images
python src/prep_oasis2_raw.py; python src/prep_t88_ours.py template
python src/prep_t88_ours.py run oasis2; python src/prep_t88_ours.py run oasis1raw
python src/prep_qc_ra1.py; python src/oasis2_overlap.py
python scripts/attach_labels.py                                         # only when starting from the shared predictions
# training (see slurm/jobs_*.txt for the exact list of runs)
python src/train_ra1.py --head ordinal --arch resnet --fold 0           # etc.
python src/train_vol3d.py --fold 0
python src/external_ra1.py; python src/train_vol3d.py --external
python src/moe_probe_ra1.py; python src/baselines_ra1.py
python src/analyze_ra1.py                                               # -> results_ra1/*.json
python src/make_ra1_figures.py
```
Earlier steps (primary benchmark, seeds, partitions, nested evaluation, community-set experiments) are listed in
`repro/COMMANDS.md`.

## License
The code in this repository is released under the MIT License (see `LICENSE`). OASIS-1 and OASIS-2 data are not part of
this repository and remain subject to the OASIS data-use terms.
