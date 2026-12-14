# Reproducing the OASIS-1 benchmark (manuscript R4)

Environment: `repro/requirements-lock.txt` (Python 3.10.11, CUDA 13.0 wheels). All commands run from the repository root.
OASIS-1 must be obtained from https://sites.wustl.edu/oasisbrains/ under its data use terms; the community slice set
(Kaggle `sohamkatlariwala/oasis-alzheimer-preprocessed-224x224`) is needed only for the secondary experiments.

## 1. Data
```
python src/prep_oasis_official.py          # streams the 12 official discs -> data/oasis_t88/{masked,unmasked,fseg}/*.png
# place oasis_cross-sectional.xlsx in data/meta/ and the community slices in data/oasis/<class>/*.jpg
python src/repro_r5.py                     # repro/config.json, fold / nested / slice manifests, figures/r5_orientation.png
python -m pytest -q tests/test_protocol.py # subject/session isolation, manifests, headline numbers
```

## 2. Training (GPU; resumable, finished runs are skipped)
```
python run_cv.py                           # primary + secondary CV runs   -> results_cv/<exp>/
python run_r5.py                           # seeds, nested, leak3, partition, hp -> results_r5/<group>/
python src/train_subject.py ...            # R3 four-class / leakage runs (see run_oasis_subject.py)
```

## 3. Analyses (predictions -> every table and figure)
```
python src/age_confound.py                 # results_cv/age_confound.json
python src/analyze_cv.py                   # results_cv/summary_cv.{json,md}, figures/cv_*.png
python src/analyze_r3.py                   # results_cv/r3.json (in-sample age-adjusted regressions, balance)
python src/analyze_r5_stats.py             # results_r5/stats.json (subject staging, B = 10 000, stability, bounds,
                                           #   baselines, calibration, sex strata, cohort flow), figures/r5_calibration.png
python src/baselines_r5.py                 # results_r5/baselines.json
python src/routing_r5.py                   # results_r5/routing.json, figures/r5_routing_spatial.png
python src/analyze_r5.py                   # results_r5/r5.json, figures/r5_learning_curves.png
python src/xai_cv.py t88m_age60; python src/xai_cv.py t88u_age60; python src/xai_sanity_diag.py
python src/xai_r5.py                       # results_r5/xai.json
python src/compute_cost_r5.py              # results_r5/compute_cost.json (idle GPU only)
python src/make_r5_figures.py              # Figs. 1, 3, 4, 5
python build_paper_r4.py                   # GHMoEViT_OASIS_Alzheimer_Paper_R4.docx (reads only the JSON files above)
```
