# -*- coding: utf-8 -*-
"""Revision analyses on saved out-of-fold predictions (CPU only). Each part writes results_ra1/<part>.json.
  auc         AUC registry (Reviewer 1.2): every AUC quoted in the paper, recomputed from the saved predictions,
              with its exact definition (level, contrast, scoring rule, fitted or not, cohort)
  resolution  resolution limit of the benchmark (Reviewer 1.3): bootstrap SE and minimum detectable difference (MDD)
              per comparison family at slice and subject level, seed and partition variance, granularity of one
              subject, and the cohort size needed to resolve differences of 0.01-0.05
  sex         sex-stratified analysis (Reviewer 1.6): AUC women - men with stratified-bootstrap CI and a
              within-class sex-permutation test, case-mix standardisation, per-contrast AUCs, score x sex interaction,
              covariates by sex, non-neural references, seed / partition stability, pooled summary across models
  voxel       paired comparisons of every network with the voxel logistic regression and SVM (Reviewer 2.5)
  ordinal     ordinal metrics (QWK, MAE, severe-error rate) for every model, CORAL ordinal heads and the
              ordinal baselines, paired with their nominal counterparts (Reviewer 2.4)
  aggregation subject-level aggregation rules for the 27 slice outputs, and the trained attention-MIL models,
              paired with mean-probability aggregation (Reviewer 2.3)
Usage: python src/analyze_ra1.py [part ...]   (default: all parts whose inputs exist)"""
import os, sys, json, glob
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logit
from sklearn.metrics import roc_auc_score, f1_score, cohen_kappa_score, balanced_accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
from analyze_cv import load, MAIN, ABL, REG, SHORT, FAMILIES
from analyze_subject import f1_macro_fast, holm
from analyze_r5_stats import subject_picks, slice_index, f1_batch, p_two_sided, p_tost
from data_cv import demographics, cohort_subjects, fold_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "results_ra1")
B = 10_000
SEVEN = ["hybrid", "vit", "swin", "maxvit", "resnet", "efficientnet", "densenet"]   # Hybrid + six pretrained
Z = stats.norm.ppf


# ------------------------------------------------------------------ loading in one canonical order (subject, path)
def canon(y, p, s, path, extra=None):
    o = np.lexsort((path, s))
    r = (y[o], p[o], s[o], path[o])
    return r + ((extra[o],) if extra is not None else ())


def load_primary():
    R = load("t88m_age60"); P = {}
    for a, runs in R.items():
        cat = lambda k: np.concatenate([runs[f][k] for f in range(5)])
        P[a] = canon(cat("y"), cat("p"), cat("subj"), cat("path"))
    return P


def load_dir(d, suffix=""):
    """results directory of train_cv / train_ra1 style runs -> {arch: dict of concatenated arrays}"""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, f"*_f0{suffix}_preds.npz"))):
        arch = os.path.basename(f)[:-len(f"_f0{suffix}_preds.npz")]
        fs = [f.replace("_f0", f"_f{k}") for k in range(5)]
        if not all(os.path.exists(x) for x in fs):
            continue
        Zs = [np.load(x) for x in fs]
        out[arch] = {k: np.concatenate([z[k] for z in Zs]) for k in Zs[0].files if Zs[0][k].ndim > 0 and k[-1] != "v"}
    return out


def subj_mean(y, p, s):
    S, first = np.unique(s, return_index=True); inv = np.searchsorted(S, s)
    ps = np.zeros((len(S), p.shape[1])); np.add.at(ps, inv, p); ps /= np.bincount(inv)[:, None]
    return S, y[first], ps


def auc_batch(score, lab):
    """row-wise ROC AUC: score, lab (B, n); lab boolean; ties averaged (Mann-Whitney)."""
    r = stats.rankdata(score, axis=1); n1 = lab.sum(1); n0 = lab.shape[1] - n1
    return ((r * lab).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def ci(v, a=95):
    lo = (100 - a) / 2
    return [float(np.percentile(v, lo)), float(np.percentile(v, 100 - lo))]


def rng3(vals):
    return [float(min(vals)), float(max(vals))]


def xlsx():
    d = pd.read_excel(os.path.join(HERE, "data", "meta", "oasis_cross-sectional.xlsx"))
    d = d[d["ID"].str.endswith("_MR1")].copy(); d["subj"] = d["ID"].str[:9]
    return d.set_index("subj")


# ------------------------------------------------------------------ part: AUC registry (R1.2)
def part_auc(P):
    y, _, s, _ = P["hybrid"]; S, ys, _ = subj_mean(*P["hybrid"][:3])
    demo = demographics().loc[S]; age = demo["Age"].values.astype(float); fem = (demo["M/F"] == "F").values
    reg = {"models": {}, "groups": {}, "age_and_covariates": {}, "nested": {}, "community": {}, "baselines": {},
           "definitions": {}}
    for a, (yy, pp, ss, _) in P.items():
        _, ysb, psb = subj_mean(yy, pp, ss)
        reg["models"][a] = {
            "subject_binary_cdr0_vs_gt0": float(roc_auc_score(ysb > 0, 1 - psb[:, 0])),
            "subject_ovr": [float(roc_auc_score(ysb == k, psb[:, k])) for k in range(3)],
            "subject_ovr_macro": float(np.mean([roc_auc_score(ysb == k, psb[:, k]) for k in range(3)])),
            "slice_binary_cdr0_vs_gt0": float(roc_auc_score(yy > 0, 1 - pp[:, 0])),
            "slice_ovr": [float(roc_auc_score(yy == k, pp[:, k])) for k in range(3)],
            "slice_ovr_macro": float(roc_auc_score(np.eye(3)[yy], pp, average="macro", multi_class="ovr"))}
    M = reg["models"]
    for g, members in (("hybrid_plus_six_pretrained", SEVEN), ("all_eighteen", list(P)),
                       ("ten_main", [a for a in MAIN if a in P])):
        reg["groups"][g] = {k: rng3([M[a][k] for a in members]) for k in
                            ("subject_binary_cdr0_vs_gt0", "slice_binary_cdr0_vs_gt0", "subject_ovr_macro", "slice_ovr_macro")}
        for k in ("subject_ovr", "slice_ovr"):
            reg["groups"][g][k + "_cdr05"] = rng3([M[a][k][1] for a in members])
    # age, sex and morphometrics alone (no model fitted: direct Mann-Whitney AUC of the raw variable)
    x = xlsx().loc[S]
    reg["age_and_covariates"] = {
        "age_direct": float(roc_auc_score(ys > 0, age)),
        "female_direct": float(roc_auc_score(ys > 0, fem.astype(float))),
        "nwbv_direct_lower_is_dementia": float(roc_auc_score(ys > 0, -x["nWBV"].values)),
        "etiv_direct": float(roc_auc_score(ys > 0, x["eTIV"].values))}
    cv = json.load(open(os.path.join(HERE, "results_cv", "age_confound.json")))["age_only"]
    r3 = json.load(open(os.path.join(HERE, "results_cv", "r3.json")))
    reg["age_and_covariates"]["age_only_crossvalidated_multinomial_lr"] = cv["t88m_age60"]["auc_cdr0_vs_rest"]
    reg["age_and_covariates"]["age_sex_insample_logistic"] = r3["age_adjusted"]["hybrid"]["auc_age_sex"]
    reg["age_and_covariates"]["age_sex_score_insample_logistic"] = {a: v["auc_age_sex_score"] for a, v in r3["age_adjusted"].items()}
    nest = json.load(open(os.path.join(HERE, "results_r5", "r5.json")))["nested"]
    for a in ("hybrid", "resnet"):
        reg["nested"][a] = {"age_sex_heldout": nest[a]["age_sex"]["auc"], "age_sex_score_heldout": nest[a]["age_sex_score"]["auc"],
                            "delta_heldout": nest[a]["age_sex_score"]["auc"] - nest[a]["age_sex"]["auc"],
                            "spline_age_sex_heldout": nest[a]["spline_age_sex"]["auc"],
                            "spline_age_sex_score_heldout": nest[a]["spline_age_sex_score"]["auc"],
                            "score_alone": nest[a]["score_alone_auc"]}
    # community redistribution: age alone, cross-validated (as in Table 13) and direct
    reg["community"]["age_only_crossvalidated"] = {k: cv[k]["auc_cdr0_vs_rest"] for k in ("kag_all", "kag_age60")}
    reg["community"]["n_subjects"] = {k: cv[k]["n_subjects"] for k in ("kag_all", "kag_age60")}
    d_all = demographics()
    for co in ("all", "age60"):
        subj, _, lab = cohort_subjects("kag", co)
        yk = np.array([lab[u] for u in subj]); ak = d_all.loc[subj, "Age"].values.astype(float)
        reg["community"][f"age_direct_kag_{co}"] = float(roc_auc_score(yk > 0, ak))     # label 0 = 'Non-Demented' folder
    bl = json.load(open(os.path.join(HERE, "results_r5", "baselines.json")))
    reg["baselines"] = {k: {"subject_binary": v["subject_auc_cdr0_vs_rest"], "subject_ovr": v["subject_auc_ovr"]} for k, v in bl.items()}
    reg["definitions"] = {
        "subject_binary_cdr0_vs_gt0": "subject level; score = 1 - mean over the 27 slices of P(CDR 0); CDR 0 vs CDR 0.5 or >= 1",
        "subject_ovr": "subject level one-vs-rest; score = mean P(class) over the 27 slices",
        "slice_*": "slice level, every slice scored separately (5 346 slices; slices of one subject are not independent)",
        "age_direct": "age itself as the score, no model fitted (Mann-Whitney AUC)",
        "age_only_crossvalidated_multinomial_lr": "out-of-fold multinomial logistic regression on age, same folds; can fall below 0.5 when age carries no signal",
        "age_sex_insample_logistic": "logistic regression on age and sex, fitted and evaluated on the same 198 subjects (apparent)",
        "nested": "nested evaluation: score generation and regression fitted inside the outer-training subjects; held-out AUC",
        "community": "Kaggle redistribution of OASIS-1 with folder labels; 'kag_age60' = CDR-labelled subjects aged >= 60 present in that redistribution"}
    return reg


# ------------------------------------------------------------------ part: resolution limit (R1.3)
def subj_f1_batch(ys, yp, picks):
    code = ys[picks] * 3 + yp[picks]
    cm = np.stack([(code == k).sum(1) for k in range(9)], 1).reshape(-1, 3, 3).astype(float)
    tp = np.diagonal(cm, axis1=1, axis2=2); fp = cm.sum(1) - tp; fn = cm.sum(2) - tp; d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0).mean(1)


def part_resolution(P):
    st = json.load(open(os.path.join(HERE, "results_r5", "stats.json")))
    r5 = json.load(open(os.path.join(HERE, "results_r5", "r5.json")))
    y, _, s, _ = P["hybrid"]; S = np.unique(s); ys = np.array([y[s == u][0] for u in S])
    out = {"families": {}, "subject_level": {}, "training_variance": {}, "granularity": {}, "cohort_size": {}}
    zz = Z(0.975) + Z(0.8)
    for fam, by in st["families"].items():
        rows = by["0"]
        ses = np.array([r["se"] for r in rows]); d = np.array([abs(r["delta"]) for r in rows])
        m = len(rows); zH = Z(1 - 0.025 / m) + Z(0.8)
        out["families"][fam] = {"n_comparisons": m, "se_median": float(np.median(ses)), "se_range": rng3(ses),
                                "mdd_unadjusted": float(zz * np.median(ses)), "mdd_holm_worst": float(zH * np.median(ses)),
                                "abs_delta_median": float(np.median(d)), "abs_delta_max": float(d.max()),
                                "n_abs_delta_below_mdd": int((d < zz * ses).sum()),
                                "rows": [{"a": r["a"], "b": r["b"], "delta": r["delta"], "se": r["se"], "ci95": r["ci95"],
                                          "ratio_to_mdd": float(abs(r["delta"]) / (zz * r["se"]))} for r in rows]}
    # subject-level paired SEs (mean-probability staging) for the same families
    pk = subject_picks(ys, 0)
    yp = {a: subj_mean(*P[a][:3])[2].argmax(1) for a in P}
    f1s = {a: subj_f1_batch(ys, yp[a], pk) for a in P}
    for fam, (foc, comps) in FAMILIES.items():
        pairs = [(foc, b) for b in comps] if foc else comps
        rows = []
        for a, b in pairs:
            dd = f1s[a] - f1s[b]
            rows.append({"a": a, "b": b, "delta": f1_macro_fast(ys, yp[a], 3) - f1_macro_fast(ys, yp[b], 3),
                         "se": float(dd.std(ddof=1)), "ci95": ci(dd), "p": p_two_sided(dd)})
        for r, ph in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = ph
        ses = [r["se"] for r in rows]
        out["subject_level"][fam] = {"se_median": float(np.median(ses)), "mdd_unadjusted": float(zz * np.median(ses)),
                                     "rows": rows}
    # training variance (seeds, partition) on the slice endpoint
    sp = r5["seeds_partition"]["models"]
    out["training_variance"] = {a: {"slice_f1_seed_sd": v["slice_f1_seed_sd"], "subject_f1_seed_sd": v["subject_f1_seed_sd"],
                                    "slice_f1_partition_change": v["partition_change_slice_f1"]} for a, v in sp.items()}
    sd_seed = float(np.median([v["slice_f1_seed_sd"] for v in sp.values()]))
    sd_part = float(np.median([abs(v["partition_change_slice_f1"]) for v in sp.values()]) / np.sqrt(2))
    se0 = out["families"]["hybrid_centred"]["se_median"]
    out["training_variance"]["summary"] = {
        "seed_sd_median": sd_seed, "partition_sd_approx": sd_part,
        "se_with_seed_variance": float(np.sqrt(se0 ** 2 + 2 * sd_seed ** 2)),
        "mdd_with_seed_variance": float(zz * np.sqrt(se0 ** 2 + 2 * sd_seed ** 2)),
        "note": "a single-seed difference between two models carries the test-sample SE plus twice the seed variance"}
    # granularity: change in subject-level macro F1 when one subject's predicted class changes
    yh = yp["hybrid"]; base = f1_macro_fast(ys, yh, 3); ch = []
    for i in range(len(ys)):
        for c in range(3):
            if c != yh[i]:
                z = yh.copy(); z[i] = c; ch.append(abs(f1_macro_fast(ys, z, 3) - base))
    out["granularity"] = {"subject_f1_one_subject_change_median": float(np.median(ch)), "max": float(max(ch)),
                          "slice_level_one_slice_change_order": float(1 / 5346)}
    # cohort size needed (SE ~ 1 / sqrt(n)) for 80 % power, two-sided 0.05, at slice level and subject level
    se_sub = out["subject_level"]["hybrid_centred"]["se_median"]
    for lvl, se in (("slice", se0), ("subject", se_sub)):
        out["cohort_size"][lvl] = {f"{dlt:.2f}": int(np.ceil(198 * (zz * se / dlt) ** 2)) for dlt in (0.01, 0.02, 0.03, 0.05)}
        out["cohort_size"][lvl + "_holm9"] = {f"{dlt:.2f}": int(np.ceil(198 * ((Z(1 - 0.025 / 9) + Z(0.8)) * se / dlt) ** 2))
                                              for dlt in (0.01, 0.02, 0.03, 0.05)}
    return out


# ------------------------------------------------------------------ part: sex (R1.6)
def sex_picks(ys, fem, seed, n=B, permute=False):
    """female / male index arrays (n, nF), (n, nM). Bootstrap: resample with replacement inside each sex x class
    cell. Permutation: within each CDR class, reassign the sex labels at random (cell counts preserved)."""
    rng = np.random.default_rng(seed); PF, PM = [], []
    for c in range(3):
        f = np.where((ys == c) & fem)[0]; m = np.where((ys == c) & ~fem)[0]
        if permute:
            allc = np.concatenate([f, m]); perm = np.argsort(rng.random((n, len(allc))), 1)
            PF.append(allc[perm[:, :len(f)]]); PM.append(allc[perm[:, len(f):]])
        else:
            PF.append(rng.choice(f, (n, len(f)))); PM.append(rng.choice(m, (n, len(m))))
    return np.concatenate(PF, 1), np.concatenate(PM, 1)


def contrast_auc(score, ys, idx, pos):
    """AUC CDR 0 vs the classes in pos, using only subjects idx (B, k) -> (B,)"""
    lab_all = ys[idx]; keep = (lab_all == 0) | np.isin(lab_all, pos)
    # rows have equal composition per cell, so every row keeps the same count
    k = keep[0].sum(); ii = idx[keep].reshape(len(idx), k)
    return auc_batch(score[ii], ys[ii] > 0)


def sex_block(score, ys, fem, bootF, bootM, permF, permM):
    w = np.array([np.mean(ys[ys > 0] == 1), np.mean(ys[ys > 0] == 2)])      # pooled case mix (70 / 30)
    res = {}
    for nm, m in (("female", fem), ("male", ~fem)):
        yy, sc = ys[m], score[m]
        res[nm] = {"n": int(m.sum()), "n_per_class": np.bincount(yy, minlength=3).tolist(),
                   "auc_binary": float(roc_auc_score(yy > 0, sc)),
                   "auc_cdr0_vs_cdr05": float(roc_auc_score(yy[yy != 2] > 0, sc[yy != 2])),
                   "auc_cdr0_vs_cdr1p": float(roc_auc_score(yy[yy != 1] > 0, sc[yy != 1])),
                   "case_mix_cdr05_share": float(np.mean(yy[yy > 0] == 1))}
        res[nm]["auc_binary_standardised"] = float(w[0] * res[nm]["auc_cdr0_vs_cdr05"] + w[1] * res[nm]["auc_cdr0_vs_cdr1p"])
    obs = res["female"]["auc_binary"] - res["male"]["auc_binary"]
    obs_std = res["female"]["auc_binary_standardised"] - res["male"]["auc_binary_standardised"]

    def deltas(F, M):
        d = auc_batch(score[F], ys[F] > 0) - auc_batch(score[M], ys[M] > 0)
        sF = w[0] * contrast_auc(score, ys, F, [1]) + w[1] * contrast_auc(score, ys, F, [2])
        sM = w[0] * contrast_auc(score, ys, M, [1]) + w[1] * contrast_auc(score, ys, M, [2])
        d05 = contrast_auc(score, ys, F, [1]) - contrast_auc(score, ys, M, [1])
        d1 = contrast_auc(score, ys, F, [2]) - contrast_auc(score, ys, M, [2])
        return d, sF - sM, d05, d1
    bd, bs, b05, b1 = deltas(bootF, bootM); pd_, ps_, p05, p1 = deltas(permF, permM)
    perm_p = lambda null, o: float((1 + (np.abs(null) >= abs(o) - 1e-12).sum()) / (len(null) + 1))
    res["delta_binary"] = {"estimate": float(obs), "ci95": ci(bd), "perm_p": perm_p(pd_, obs)}
    res["delta_standardised"] = {"estimate": float(obs_std), "ci95": ci(bs), "perm_p": perm_p(ps_, obs_std)}
    o05 = res["female"]["auc_cdr0_vs_cdr05"] - res["male"]["auc_cdr0_vs_cdr05"]
    o1 = res["female"]["auc_cdr0_vs_cdr1p"] - res["male"]["auc_cdr0_vs_cdr1p"]
    res["delta_cdr0_vs_cdr05"] = {"estimate": float(o05), "ci95": ci(b05), "perm_p": perm_p(p05, o05)}
    res["delta_cdr0_vs_cdr1p"] = {"estimate": float(o1), "ci95": ci(b1), "perm_p": perm_p(p1, o1)}
    # where does the gap come from: within-class score shift men vs women (AUC P(score_M > score_F))
    res["within_class_male_vs_female_auc"] = [float(roc_auc_score(np.r_[np.zeros((ys == c)[fem].sum()), np.ones((ys == c)[~fem].sum())],
                                                                  np.r_[score[(ys == c) & fem], score[(ys == c) & ~fem]])) for c in range(3)]
    res["within_class_mw_p"] = [float(stats.mannwhitneyu(score[(ys == c) & ~fem], score[(ys == c) & fem]).pvalue) for c in range(3)]
    res["_boot"] = bd; res["_perm"] = pd_; res["_boot_std"] = bs; res["_perm_std"] = ps_
    return res


def control_shift(score, ys, x):
    """CDR 0 subjects only: OLS of the logit dementia score on male sex, adjusted for age, then also for nWBV
    (whole-brain atrophy) -> is the higher score of male controls explained by age or global atrophy?"""
    import statsmodels.api as sm
    m = ys == 0; d = x[m]; z = logit(np.clip(score[m], 1e-4, 1 - 1e-4))
    male = (d["M/F"] == "M").values.astype(float); out = {}
    for nm, cols in (("age", ["Age"]), ("age_nwbv", ["Age", "nWBV"]), ("age_nwbv_etiv", ["Age", "nWBV", "eTIV"])):
        X = sm.add_constant(np.c_[male, d[cols].values.astype(float)]); f = sm.OLS(z, X).fit(cov_type="HC3")
        out[nm] = {"male_coef_logit": float(f.params[1]), "ci95": f.conf_int()[1].tolist(), "p": float(f.pvalues[1]),
                   "male_coef_sd_units": float(f.params[1] / z.std())}
    return out


def interaction_test(score, ys, fem, age):
    import statsmodels.api as sm
    z = logit(np.clip(score, 1e-4, 1 - 1e-4)); z = (z - z.mean()) / z.std()
    male = (~fem).astype(float); a = (age - age.mean()) / age.std()
    X0 = sm.add_constant(np.c_[z, male, a]); X1 = np.c_[X0, z * male]
    m0 = sm.Logit(ys > 0, X0).fit(disp=0); m1 = sm.Logit(ys > 0, X1).fit(disp=0)
    lr = 2 * (m1.llf - m0.llf)
    return {"interaction_coef": float(m1.params[-1]), "interaction_ci95": m1.conf_int()[-1].tolist(),
            "lr_chi2": float(lr), "p": float(stats.chi2.sf(lr, 1)),
            "score_or_women_per_sd": float(np.exp(m1.params[1])),
            "score_or_men_per_sd": float(np.exp(m1.params[1] + m1.params[-1]))}


def part_sex(P):
    y, _, s, _ = P["hybrid"]; S, ys, _ = subj_mean(*P["hybrid"][:3])
    x = xlsx().loc[S]; fem = (x["M/F"] == "F").values; age = x["Age"].values.astype(float)
    bootF, bootM = sex_picks(ys, fem, 0); permF, permM = sex_picks(ys, fem, 1, permute=True)
    out = {"models": {}, "covariates": {}, "references": {}, "stability": {}, "pooled": {}}
    models = [a for a in SEVEN + ["swin_dense", "simplecnn", "ghmoe_conv"] if a in P]
    boots, perms, bstd, pstd = [], [], [], []
    for a in models:
        _, _, ps = subj_mean(*P[a][:3]); sc = 1 - ps[:, 0]
        r = sex_block(sc, ys, fem, bootF, bootM, permF, permM)
        if a in SEVEN:
            boots.append(r["_boot"]); perms.append(r["_perm"]); bstd.append(r["_boot_std"]); pstd.append(r["_perm_std"])
        for k in [k for k in r if k.startswith("_")]:
            r.pop(k)
        r["interaction"] = interaction_test(sc, ys, fem, age)
        r["control_shift"] = control_shift(sc, ys, x)
        out["models"][a] = r
    ph = holm([out["models"][a]["delta_binary"]["perm_p"] for a in SEVEN])
    for a, p in zip(SEVEN, ph):
        out["models"][a]["delta_binary"]["perm_p_holm7"] = p
    ph = holm([out["models"][a]["interaction"]["p"] for a in SEVEN])
    for a, p in zip(SEVEN, ph):
        out["models"][a]["interaction"]["p_holm7"] = p
    # pooled over the seven models: one pre-specified summary (mean of the seven deltas, same resamples)
    obs = np.mean([out["models"][a]["delta_binary"]["estimate"] for a in SEVEN])
    obs_s = np.mean([out["models"][a]["delta_standardised"]["estimate"] for a in SEVEN])
    mb, mp = np.mean(boots, 0), np.mean(perms, 0); mbs, mps = np.mean(bstd, 0), np.mean(pstd, 0)
    out["pooled"] = {"mean_delta_binary": float(obs), "ci95": ci(mb), "perm_p": float((1 + (np.abs(mp) >= abs(obs)).sum()) / (B + 1)),
                     "mean_delta_standardised": float(obs_s), "ci95_standardised": ci(mbs),
                     "perm_p_standardised": float((1 + (np.abs(mps) >= abs(obs_s)).sum()) / (B + 1))}
    # covariates by sex and class
    cov = {}
    for c in range(3):
        for nm, m in (("female", fem), ("male", ~fem)):
            d = x[(ys == c) & m]
            cov[f"{['CDR0', 'CDR0.5', 'CDR1+'][c]}_{nm}"] = {k: [float(d[k].mean()), float(d[k].std())] for k in
                                                              ("Age", "MMSE", "Educ", "SES", "eTIV", "nWBV", "ASF")}
            cov[f"{['CDR0', 'CDR0.5', 'CDR1+'][c]}_{nm}"]["n"] = int(len(d))
    tests = {}
    for k in ("Age", "MMSE", "eTIV", "nWBV", "Educ"):
        for c in range(3):
            a_, b_ = x.loc[(ys == c) & fem, k].dropna(), x.loc[(ys == c) & ~fem, k].dropna()
            tests[f"{k}_CDR{['0', '0.5', '1+'][c]}"] = {"mw_p": float(stats.mannwhitneyu(a_, b_).pvalue),
                                                        "female_mean": float(a_.mean()), "male_mean": float(b_.mean())}
    cov["female_vs_male_tests"] = tests
    out["covariates"] = cov
    # non-neural references: raw nWBV (no fitting) and the morphometric / voxel baselines
    nwbv = -x["nWBV"].values
    out["references"]["nwbv_direct"] = {nm: float(roc_auc_score(ys[m] > 0, nwbv[m])) for nm, m in (("female", fem), ("male", ~fem))}
    out["references"]["age_direct"] = {nm: float(roc_auc_score(ys[m] > 0, age[m])) for nm, m in (("female", fem), ("male", ~fem))}
    for kind in ("voxel_lr", "voxel_svm", "morpho"):
        f = os.path.join(OUT, "baselines", f"{kind}_preds.npz")
        if os.path.exists(f):
            z = np.load(f); Sb, yb, pb = subj_mean(z["y"], z["p"], z["subj"]); assert (Sb == S).all()
            r = sex_block(1 - pb[:, 0], ys, fem, bootF, bootM, permF, permM)
            out["references"][kind] = {k: v for k, v in r.items() if not k.startswith("_")}
    # stability across training seeds and a second partition
    for tag, d, suf in (("seed1", "seeds", "_s1"), ("seed2", "seeds", "_s2"), ("partition1", "partition", "_r1")):
        runs = load_dir(os.path.join(HERE, "results_r5", d, "t88m_age60"), suf)
        for a, v in runs.items():
            Sx, yx, px = subj_mean(v["y"], v["p"], v["subj"]); assert (Sx == S).all()
            sc = 1 - px[:, 0]
            out["stability"].setdefault(a, {})[tag] = {
                "auc_female": float(roc_auc_score(ys[fem] > 0, sc[fem])), "auc_male": float(roc_auc_score(ys[~fem] > 0, sc[~fem]))}
            out["stability"][a][tag]["delta"] = out["stability"][a][tag]["auc_female"] - out["stability"][a][tag]["auc_male"]
    return out


# ------------------------------------------------------------------ part: voxel baselines in the paired comparisons (R2.5)
def paired_family(P, pairs, y, SI, ys, seeds=(0,)):
    rows = []
    for seed in seeds:
        pk = subject_picks(ys, seed); pk_sl = SI[pk].reshape(B, -1).astype(np.int32)
        F = {}
        for a in {x for pr in pairs for x in pr}:
            F[a] = f1_batch(y, P[a][1].argmax(1), pk_sl)
        rr = []
        for a, b in pairs:
            d = F[a] - F[b]
            est = f1_macro_fast(y, P[a][1].argmax(1), 3) - f1_macro_fast(y, P[b][1].argmax(1), 3)
            rr.append({"a": a, "b": b, "delta": float(est), "se": float(d.std(ddof=1)), "ci95": ci(d), "ci90": ci(d, 90),
                       "p": p_two_sided(d), "tost_0.05": p_tost(d, 0.05), "tost_0.03": p_tost(d, 0.03)})
        for r, ph in zip(rr, holm([r["p"] for r in rr])):
            r["p_holm"] = ph
        for m in ("0.05", "0.03"):
            for r, ph in zip(rr, holm([r[f"tost_{m}"] for r in rr])):
                r[f"tost_holm_{m}"] = ph; r[f"equiv_{m}"] = bool(ph < 0.05)
        rows.append(rr)
    return rows[0] if len(seeds) == 1 else rows


def subject_family(P, pairs, ys):
    pk = subject_picks(ys, 0); rows = []
    yp = {a: subj_mean(*P[a][:3])[2].argmax(1) for a in {x for pr in pairs for x in pr}}
    F = {a: subj_f1_batch(ys, v, pk) for a, v in yp.items()}
    for a, b in pairs:
        d = F[a] - F[b]
        rows.append({"a": a, "b": b, "delta": f1_macro_fast(ys, yp[a], 3) - f1_macro_fast(ys, yp[b], 3),
                     "se": float(d.std(ddof=1)), "ci95": ci(d), "p": p_two_sided(d)})
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = ph
    return rows


def add_baselines(P):
    for kind in ("voxel_lr", "voxel_svm", "voxel_ord"):
        f = os.path.join(OUT, "baselines", f"{kind}_preds.npz")
        if os.path.exists(f):
            z = np.load(f); P[kind] = canon(z["y"], z["p"], z["subj"], z["path"])
    return P


def part_voxel(P):
    y, _, s, _ = P["hybrid"]; S = np.unique(s); ys = np.array([y[s == u][0] for u in S]); SI = slice_index(s, S)
    out = {}
    for base in ("voxel_lr", "voxel_svm"):
        if base not in P:
            continue
        assert (P[base][2] == s).all() and (P[base][0] == y).all()
        nets = [a for a in MAIN + ABL + REG if a in P]
        main = [a for a in MAIN if a in P]
        out[base] = {"slice_f1": f1_macro_fast(y, P[base][1].argmax(1), 3),
                     "family_main_vs_baseline_slice": paired_family(P, [(a, base) for a in main], y, SI, ys),
                     "family_main_vs_baseline_subject": subject_family(P, [(a, base) for a in main], ys),
                     "all_networks_vs_baseline_slice_unadjusted": paired_family(P, [(a, base) for a in nets], y, SI, ys)}
        mc = paired_family(P, [(a, base) for a in main], y, SI, ys, seeds=(1, 2, 3, 4))
        out[base]["mc_stability_p_holm_range"] = {a: rng3([r[i]["p_holm"] for r in mc]) for i, a in enumerate(main)}
    return out


# ------------------------------------------------------------------ part: ordinal (R2.4)
def ord_metrics(y, yp):
    return {"qwk": float(cohen_kappa_score(y, yp, weights="quadratic")), "mae": float(np.abs(y - yp).mean()),
            "severe_error_rate": float(np.mean(np.abs(y - yp) == 2)),
            "macro_f1": f1_macro_fast(y, yp, 3), "balanced_accuracy": float(balanced_accuracy_score(y, yp))}


def coral_load(d):
    """CORAL runs: slice decisions from the threshold rule; subject decision from the mean cumulative probabilities."""
    out = {}
    for a, v in load_dir(d).items():
        y, p, s, path, q = canon(v["y"], v["p"], v["subj"], v["path"], v["q"])
        pred = (q > 0.5).sum(1)
        S, ys, qs = subj_mean(y, q, s)
        out[a] = {"y": y, "p": p, "s": s, "path": path, "pred": pred, "ys": ys, "pred_s": (qs > 0.5).sum(1),
                  "score_s": qs[:, 0]}
    return out


def part_ordinal(P):
    y, _, s, _ = P["hybrid"]; S = np.unique(s); ys = np.array([y[s == u][0] for u in S]); SI = slice_index(s, S)
    out = {"nominal": {}, "coral": {}, "paired": {}, "baselines": {}}
    for a, (yy, pp, ss, _) in P.items():
        _, ysb, psb = subj_mean(yy, pp, ss)
        out["nominal"][a] = {"slice": ord_metrics(yy, pp.argmax(1)), "subject": ord_metrics(ysb, psb.argmax(1)),
                             "subject_expected_grade_spearman": float(stats.spearmanr(ysb, psb @ np.arange(3))[0])}
    C = coral_load(os.path.join(OUT, "ordinal"))
    pk = subject_picks(ys, 0); pk_sl = SI[pk].reshape(B, -1).astype(np.int32)

    def qwk_batch(yt, yp_, picks):                              # subject level QWK per replicate (vectorised)
        a = yt[picks]; b = yp_[picks]; n = a.shape[1]
        W = (np.arange(3)[:, None] - np.arange(3)[None]) ** 2 / 4.0
        O = np.stack([((a == i) & (b == j)).sum(1) for i in range(3) for j in range(3)], 1).reshape(-1, 3, 3) / n
        E = O.sum(2)[:, :, None] * O.sum(1)[:, None, :]
        return 1 - (W * O).sum((1, 2)) / (W * E).sum((1, 2))
    for a, v in C.items():
        assert (v["s"] == s).all()
        out["coral"][a] = {"slice": ord_metrics(v["y"], v["pred"]), "subject": ord_metrics(v["ys"], v["pred_s"]),
                           "subject_auc_binary": float(roc_auc_score(v["ys"] > 0, v["score_s"]))}
        if a in P:
            d_sl = f1_batch(y, v["pred"], pk_sl) - f1_batch(y, P[a][1].argmax(1), pk_sl)
            ypn = subj_mean(*P[a][:3])[2].argmax(1)
            d_sub = subj_f1_batch(ys, v["pred_s"], pk) - subj_f1_batch(ys, ypn, pk)
            d_q = qwk_batch(ys, v["pred_s"], pk) - qwk_batch(ys, ypn, pk)
            out["paired"][a] = {
                "slice_f1_delta": float(f1_macro_fast(y, v["pred"], 3) - f1_macro_fast(y, P[a][1].argmax(1), 3)),
                "slice_f1_ci95": ci(d_sl), "slice_f1_p": p_two_sided(d_sl),
                "subject_f1_delta": float(f1_macro_fast(ys, v["pred_s"], 3) - f1_macro_fast(ys, ypn, 3)),
                "subject_f1_ci95": ci(d_sub), "subject_f1_p": p_two_sided(d_sub),
                "subject_qwk_delta": float(cohen_kappa_score(ys, v["pred_s"], weights="quadratic") -
                                           cohen_kappa_score(ys, ypn, weights="quadratic")),
                "subject_qwk_ci95": ci(d_q), "subject_qwk_p": p_two_sided(d_q)}
    if out["paired"]:
        ks = list(out["paired"])
        for key in ("slice_f1_p", "subject_f1_p", "subject_qwk_p"):
            for a, p in zip(ks, holm([out["paired"][a][key] for a in ks])):
                out["paired"][a][key + "_holm"] = p
    bl = os.path.join(OUT, "baselines", "baselines.json")
    if os.path.exists(bl):
        for kind in ("voxel_lr", "voxel_ord", "morpho", "morpho_ord"):
            f = os.path.join(OUT, "baselines", f"{kind}_preds.npz")
            if os.path.exists(f):
                z = np.load(f)
                if kind.startswith("morpho"):
                    o = np.argsort(z["subj"]); out["baselines"][kind] = {"subject": ord_metrics(z["y"][o], z["p"][o].argmax(1))}
                else:
                    yy, pp, ss, _ = canon(z["y"], z["p"], z["subj"], z["path"]); _, ysb, psb = subj_mean(yy, pp, ss)
                    out["baselines"][kind] = {"slice": ord_metrics(yy, pp.argmax(1)), "subject": ord_metrics(ysb, psb.argmax(1))}
    return out


# ------------------------------------------------------------------ part: aggregation (R2.3)
def aggregate(P3, rule):
    """P3: (n_subjects, 27, 3) slice probabilities in z order -> (n_subjects, 3) subject scores"""
    if rule == "mean":
        return P3.mean(1)
    if rule == "median":
        m = np.median(P3, 1); return m / m.sum(1, keepdims=True)
    if rule == "geometric":
        l = np.log(np.clip(P3, 1e-8, 1)).mean(1); e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
    if rule == "majority":
        v = np.stack([(P3.argmax(2) == k).sum(1) for k in range(3)], 1).astype(float)
        return (v + 1e-3 * P3.mean(1)) / 27                     # mean probability breaks ties
    if rule == "trimmed":
        return stats.trim_mean(P3, 0.1, axis=1)
    if rule == "central9":
        return P3[:, 9:18].mean(1)                             # z = 66-82, the slices through the medial temporal lobes
    if rule == "confidence_weighted":
        H = -(P3 * np.log(np.clip(P3, 1e-8, 1))).sum(2); w = np.exp(-H); w /= w.sum(1, keepdims=True)
        return (P3 * w[..., None]).sum(1)
    if rule == "max_confidence_slice":
        i = P3.max(2).argmax(1); return P3[np.arange(len(P3)), i]
    raise ValueError(rule)


RULES = ["mean", "median", "geometric", "majority", "trimmed", "central9", "confidence_weighted", "max_confidence_slice"]


def part_aggregation(P):
    y, _, s, path = P["hybrid"]; S = np.unique(s); ys = np.array([y[s == u][0] for u in S]); SI = slice_index(s, S)
    pk = subject_picks(ys, 0); out = {"rules": {}, "mil": {}, "definitions": {
        "median": "per-class median over slices, renormalised", "geometric": "normalised geometric mean (mean log-probability)",
        "majority": "majority vote of slice decisions (ties: mean probability)", "trimmed": "10 % trimmed mean per class",
        "central9": "mean over the central 9 slices (z = 66-82)", "confidence_weighted": "weights exp(-entropy)",
        "max_confidence_slice": "the single most confident slice"}}
    models = [a for a in SEVEN + ["swin_dense", "simplecnn", "ghmoe", "ghmoe_conv"] if a in P]
    for a in models:
        P3 = P[a][1][SI]; base = aggregate(P3, "mean").argmax(1); fb = subj_f1_batch(ys, base, pk); r = {}
        for rule in RULES:
            q = aggregate(P3, rule); yp = q.argmax(1); fr = subj_f1_batch(ys, yp, pk); d = fr - fb
            r[rule] = {"subject_f1": f1_macro_fast(ys, yp, 3), "subject_ba": float(balanced_accuracy_score(ys, yp)),
                       "subject_auc_binary": float(roc_auc_score(ys > 0, 1 - q[:, 0])),
                       "qwk": float(cohen_kappa_score(ys, yp, weights="quadratic")),
                       "delta_vs_mean": float(f1_macro_fast(ys, yp, 3) - f1_macro_fast(ys, base, 3)),
                       "delta_ci95": ci(d) if rule != "mean" else [0.0, 0.0], "p": p_two_sided(d) if rule != "mean" else 1.0}
        ph = holm([r[k]["p"] for k in RULES[1:]])
        for k, p in zip(RULES[1:], ph):
            r[k]["p_holm"] = p
        out["rules"][a] = r
    # trained attention-MIL (subject-level outputs), paired with the same architecture's mean aggregation
    mil = load_dir(os.path.join(OUT, "mil"))
    for a, v in mil.items():
        o = np.argsort(v["subj"]); Sx = v["subj"][o]; assert (Sx == S).all()
        pm = v["p"][o]; yp = pm.argmax(1)
        r = {"subject_f1": f1_macro_fast(ys, yp, 3), "subject_ba": float(balanced_accuracy_score(ys, yp)),
             "subject_auc_binary": float(roc_auc_score(ys > 0, 1 - pm[:, 0])), "qwk": float(cohen_kappa_score(ys, yp, weights="quadratic"))}
        if a in P:
            base = aggregate(P[a][1][SI], "mean").argmax(1)
            d = subj_f1_batch(ys, yp, pk) - subj_f1_batch(ys, base, pk)
            r.update({"delta_vs_mean_aggregation": r["subject_f1"] - f1_macro_fast(ys, base, 3), "ci95": ci(d), "p": p_two_sided(d)})
        if "att" in v:
            att = v["att"][o]; r["attention_mean_by_slice"] = att.mean(0).tolist()
            r["attention_entropy_ratio"] = float((-(att * np.log(np.clip(att, 1e-12, 1))).sum(1)).mean() / np.log(att.shape[1]))
        out["mil"][a] = r
    # volumetric 3-D CNN (whole brain, 2 mm): per training seed, and paired with mean-aggregated slice models
    out["vol3d"] = {}
    for suf, nm in (("", "seed0"), ("_s1", "seed1"), ("_s2", "seed2")):
        v = load_dir(os.path.join(OUT, "vol3d"), suf).get("vol3d")
        if v is None:
            continue
        o = np.argsort(v["subj"]); assert (v["subj"][o] == S).all()
        pm = v["p"][o]; yp = pm.argmax(1)
        r = {"subject_f1": f1_macro_fast(ys, yp, 3), "subject_ba": float(balanced_accuracy_score(ys, yp)),
             "subject_auc_binary": float(roc_auc_score(ys > 0, 1 - pm[:, 0])),
             "subject_auc_ovr05": float(roc_auc_score(ys == 1, pm[:, 1])), "qwk": float(cohen_kappa_score(ys, yp, weights="quadratic"))}
        if nm == "seed0":
            f3 = subj_f1_batch(ys, yp, pk); r["paired_subject_f1"] = {}
            for a in ("resnet", "hybrid", "swin_dense"):
                if a in P:
                    base = aggregate(P[a][1][SI], "mean").argmax(1); d = f3 - subj_f1_batch(ys, base, pk)
                    r["paired_subject_f1"][a] = {"delta": r["subject_f1"] - f1_macro_fast(ys, base, 3), "ci95": ci(d), "p": p_two_sided(d)}
            r["ci95_subject_f1"] = ci(f3)
        out["vol3d"][nm] = r
    if len(out["vol3d"]) == 3:
        out["vol3d"]["seed_mean_sd"] = {k: [float(np.mean([out["vol3d"][s][k] for s in ("seed0", "seed1", "seed2")])),
                                            float(np.std([out["vol3d"][s][k] for s in ("seed0", "seed1", "seed2")], ddof=1))]
                                        for k in ("subject_f1", "subject_ba", "subject_auc_binary", "subject_auc_ovr05", "qwk")}
    return out


# ------------------------------------------------------------------ part: external validation (R2.7)
def boot_subject(ys, ps, n=2000, seed=0, yp=None):
    """class-stratified subject bootstrap of subject-level metrics; ps (n_subj, 3); yp optional decisions"""
    rng = np.random.default_rng(seed); idx = [np.where(ys == c)[0] for c in range(3)]
    yp = ps.argmax(1) if yp is None else yp
    V = {"f1": [], "ba": [], "auc_binary": [], "auc_ovr05": [], "qwk": []}
    for _ in range(n):
        k = np.concatenate([rng.choice(ix, len(ix)) for ix in idx if len(ix)])
        y, p, d = ys[k], ps[k], yp[k]
        V["f1"].append(f1_macro_fast(y, d, 3)); V["ba"].append(balanced_accuracy_score(y, d))
        V["auc_binary"].append(roc_auc_score(y > 0, 1 - p[:, 0])); V["auc_ovr05"].append(roc_auc_score(y == 1, p[:, 1]))
        V["qwk"].append(cohen_kappa_score(y, d, weights="quadratic"))
    return {k: ci(v) for k, v in V.items()}


def subj_metrics(ys, ps, yp=None):
    yp = ps.argmax(1) if yp is None else yp
    return {"f1": f1_macro_fast(ys, yp, 3), "ba": float(balanced_accuracy_score(ys, yp)),
            "auc_binary": float(roc_auc_score(ys > 0, 1 - ps[:, 0])), "auc_ovr05": float(roc_auc_score(ys == 1, ps[:, 1])),
            "qwk": float(cohen_kappa_score(ys, yp, weights="quadratic")),
            "confusion": np.bincount(ys * 3 + yp, minlength=9).reshape(3, 3).tolist(),
            "predicted_class_share": np.bincount(yp, minlength=3).tolist()}


def oasis2_demo():
    d = pd.read_excel(os.path.join(HERE, "data", "meta", "oasis_longitudinal_demographics.xlsx"))
    return d[d["Visit"] == 1].set_index("Subject ID")


def external_voxel_lr(S2, files2, lab2):
    """voxel LR (same features and tuning as the internal baseline) fitted on all 198 primary participants and applied
    to the OASIS-2 slices"""
    import baselines_r5 as b5
    subj, files, lab = cohort_subjects("t88m", "age60")
    X, Ssl = b5.load_slices(files); Y = np.array([lab[s] for s in Ssl])
    out = {}
    for kind in ("voxel_lr", "voxel_svm"):
        m, C = b5.fit_tuned(kind, X, Y, Ssl)
        X2, S2sl = b5.load_slices({s: files2[s] for s in S2})
        p = b5.proba(m, X2); y = np.array([lab2[s] for s in S2sl])
        out[kind] = {"y": y, "p": p, "subj": S2sl, "C": C}
    return out


def part_external(P):
    ext = os.path.join(OUT, "external")
    sys.path.insert(0, os.path.dirname(__file__))
    from external_ra1 import oasis2_items
    files2, lab2 = oasis2_items(); S2 = np.array(sorted(files2)); ys2 = np.array([lab2[s] for s in S2])
    d2 = oasis2_demo().loc[S2]; fem2 = (d2["M/F"] == "F").values; age2 = d2["Age"].values.astype(float)
    out = {"cohort": {}, "models": {}, "internal_reference": {}, "paired_oasis2": {}, "references": {}, "sex": {},
           "pipeline_shift": {}, "overlap": {}}
    ov = os.path.join(OUT, "oasis2_overlap.json")
    if os.path.exists(ov):
        o = json.load(open(ov)); out["overlap"] = {k: o[k] for k in ("n_oasis2", "flagged", "exclude", "same_subject_two_pipelines_r",
                                                                   "different_subject_r", "different_person_same_pipeline_r",
                                                                   "threshold_official", "threshold_reprocessed",
                                                                   "oasis2_best_match_r", "summary") if k in o}
    for c, nm in enumerate(["CDR0", "CDR0.5", "CDR1+"]):
        d = d2[ys2 == c]
        out["cohort"][nm] = {"n": int(len(d)), "age_mean": float(d["Age"].mean()), "age_sd": float(d["Age"].std()),
                             "age_range": [int(d["Age"].min()), int(d["Age"].max())], "female": int((d["M/F"] == "F").sum()),
                             "mmse_mean": float(d["MMSE"].mean()), "educ_years_mean": float(d["EDUC"].mean())}
    out["cohort"]["cdr2_at_visit1"] = int((oasis2_demo()["CDR"] == 2).sum())
    S2sorted = list(S2)
    subj_scores = {}
    for f in sorted(glob.glob(os.path.join(ext, "*__oasis2.npz"))):
        grp, tag, _ = os.path.basename(f)[:-4].split("__")
        z = np.load(f)
        if "path" in z.files:                                       # slice model
            y, p, s, path = canon(z["y"], z["p"], z["subj"], z["path"])
            Sx, ysx, ps = subj_mean(y, p, s)
            if grp.startswith("ordinal"):
                _, _, qs = subj_mean(y, z["q"][np.lexsort((z["path"], z["subj"]))], s); yp = (qs > 0.5).sum(1)
                sl_pred = (z["q"][np.lexsort((z["path"], z["subj"]))] > 0.5).sum(1)
            else:
                yp = ps.argmax(1); sl_pred = p.argmax(1)
            r = {"slice_f1": f1_macro_fast(y, sl_pred, 3)}
        else:
            o = np.argsort(z["subj"]); Sx, ysx, ps = z["subj"][o], z["y"][o], z["p"][o]; yp = ps.argmax(1); r = {}
        assert list(Sx) == S2sorted and (ysx == ys2).all()
        r.update(subj_metrics(ys2, ps, yp)); r["ci95"] = boot_subject(ys2, ps, yp=yp)
        out["models"][f"{grp}/{tag}"] = r; subj_scores[f"{grp}/{tag}"] = (ps, yp)
    # seed summaries for models with three seeds
    for grp, archs in (("nominal_full", ("hybrid", "resnet", "swin_dense")), ("vol3d_full", ("vol3d",))):
        for a in archs:
            ks = [f"{grp}/{a}_full"] + [f"{grp}/{a}_full_s{k}" for k in (1, 2)]
            if all(k in out["models"] for k in ks):
                out["models"][f"{grp}/{a}_seeds"] = {m: [float(np.mean([out["models"][k][m] for k in ks])),
                                                         float(np.std([out["models"][k][m] for k in ks], ddof=1))]
                                                     for m in ("f1", "ba", "auc_binary", "auc_ovr05", "qwk", "slice_f1")
                                                     if m in out["models"][ks[0]]}
    # internal (cross-validated, OOF) reference values of the same models
    for a in P:
        _, ysb, psb = subj_mean(*P[a][:3])
        out["internal_reference"][a] = {"slice_f1": f1_macro_fast(P[a][0], P[a][1].argmax(1), 3), **{k: v for k, v in subj_metrics(ysb, psb).items()
                                                                                                    if k in ("f1", "ba", "auc_binary", "auc_ovr05", "qwk")}}
    # paired subject-level comparisons on OASIS-2: Hybrid against every other seed-0 full-cohort model
    pk = subject_picks(ys2, 0, n=B)
    nom = {k.split("/")[1][:-5]: v for k, v in subj_scores.items() if k.startswith("nominal_full/") and k.endswith("_full")}
    if "hybrid" in nom:
        F = {a: subj_f1_batch(ys2, v[1], pk) for a, v in nom.items()}
        rows = []
        for b in [a for a in nom if a != "hybrid"]:
            d = F["hybrid"] - F[b]
            rows.append({"a": "hybrid", "b": b, "delta": f1_macro_fast(ys2, nom["hybrid"][1], 3) - f1_macro_fast(ys2, nom[b][1], 3),
                         "ci95": ci(d), "p": p_two_sided(d)})
        for r, ph in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = ph
        out["paired_oasis2"]["hybrid_vs_others_subject_f1"] = rows
        # binary AUC differences (paired, same resamples)
        auc_rows = []
        lab_b = ys2[pk] > 0
        A = {a: auc_batch((1 - v[0][:, 0])[pk], lab_b) for a, v in nom.items()}
        for b in [a for a in nom if a != "hybrid"]:
            d = A["hybrid"] - A[b]
            auc_rows.append({"a": "hybrid", "b": b, "delta": float(roc_auc_score(ys2 > 0, 1 - nom["hybrid"][0][:, 0]) -
                                                                   roc_auc_score(ys2 > 0, 1 - nom[b][0][:, 0])),
                             "ci95": ci(d), "p": p_two_sided(d)})
        for r, ph in zip(auc_rows, holm([r["p"] for r in auc_rows])):
            r["p_holm"] = ph
        out["paired_oasis2"]["hybrid_vs_others_auc_binary"] = auc_rows
    # non-neural references on OASIS-2
    out["references"]["age_direct_auc"] = float(roc_auc_score(ys2 > 0, age2))
    out["references"]["nwbv_direct_auc"] = float(roc_auc_score(ys2 > 0, -d2["nWBV"].values))
    try:
        vx = external_voxel_lr(list(S2), files2, lab2)
        for kind, v in vx.items():
            y, p, s, _ = canon(v["y"], v["p"], v["subj"], v["subj"])
            Sx, ysx, ps = subj_mean(y, p, s)
            r = {"slice_f1": f1_macro_fast(y, p.argmax(1), 3), **subj_metrics(ys2, ps), "C": v["C"]}
            r["ci95"] = boot_subject(ys2, ps); out["references"][kind] = r; subj_scores[f"ref/{kind}"] = (ps, ps.argmax(1))
    except Exception as e:
        out["references"]["voxel_error"] = repr(e)
    # leakage demonstration: seed-0 nominal full-cohort models on the OASIS-2 participants matched to OASIS-1
    # primary-cohort participants (seen in training)
    out["overlap_leakage"] = {}
    for f in sorted(glob.glob(os.path.join(ext, "nominal_full__*_full__oasis2overlap.npz"))):
        a = os.path.basename(f).split("__")[1][:-5]; z = np.load(f)
        y, p, s, path = canon(z["y"], z["p"], z["subj"], z["path"]); Sx, ysx, ps = subj_mean(y, p, s)
        r = {"slice_f1": f1_macro_fast(y, p.argmax(1), 3), **subj_metrics(ysx, ps), "n": int(len(Sx)),
             "n_by_class": np.bincount(ysx, minlength=3).tolist()}
        r["ci95"] = boot_subject(ysx, ps); out["overlap_leakage"][a] = r
    # sex replication (pre-specified from the internal analysis): AUC women - men, case-mix standardised, and the
    # shift of male controls, for the seven seed-0 full-cohort models
    boots, perms = [], []
    cells = [int(((ys2 == c) & (fem2 == fs)).sum()) for c in range(3) for fs in (True, False)]
    try:
        if min(cells) < 5:
            raise ValueError(f"smallest class x sex cell has {min(cells)} participants (< 5): replication not run")
        bootF, bootM = sex_picks(ys2, fem2, 0); permF, permM = sex_picks(ys2, fem2, 1, permute=True)
        for a in SEVEN:
            if a not in nom:
                continue
            sc = 1 - nom[a][0][:, 0]
            r = sex_block(sc, ys2, fem2, bootF, bootM, permF, permM); boots.append(r["_boot"]); perms.append(r["_perm"])
            out["sex"][a] = {k: v for k, v in r.items() if not k.startswith("_")}
    except Exception as e:                                          # too few participants of one sex in a class
        out["sex"] = {"skipped": str(e)}; boots = []
    out["sex"]["n_by_class_and_sex"] = {f"{c}{'F' if fsex else 'M'}": int(((ys2 == c) & (fem2 == fsex)).sum())
                                        for c in range(3) for fsex in (True, False)}
    if boots:
        obs = np.mean([out["sex"][a]["delta_binary"]["estimate"] for a in out["sex"]])
        mp = np.mean(perms, 0)
        out["sex"]["pooled"] = {"mean_delta_binary": float(obs), "ci95": ci(np.mean(boots, 0)),
                                "perm_p": float((1 + (np.abs(mp) >= abs(obs)).sum()) / (B + 1)),
                                "n_female": int(fem2.sum()), "n_male": int((~fem2).sum())}
    # pipeline shift: fold-0 models, the same 40 held-out subjects under the official and the re-implemented pipeline
    R0 = load("t88m_age60")
    for f in sorted(glob.glob(os.path.join(ext, "cv_f0__*__oasis1ours_f0test.npz"))):
        tag = os.path.basename(f).split("__")[1]; a = tag[:-3]; z = np.load(f)
        if a == "vol3d":
            zo = np.load(os.path.join(OUT, "vol3d", "vol3d_f0_preds.npz")); o1, o2 = np.argsort(zo["subj"]), np.argsort(z["subj"])
            ysA, psA, psB = zo["y"][o1], zo["p"][o1], z["p"][o2]
            out["pipeline_shift"][a] = {"official": subj_metrics(ysA, psA), "reimplemented": subj_metrics(ysA, psB),
                                        "subject_agreement": float((psA.argmax(1) == psB.argmax(1)).mean())}
            continue
        r0 = R0[a][0]
        yA, pA, sA, paA = canon(r0["y"], r0["p"], r0["subj"], r0["path"]); yB, pB, sB, paB = canon(z["y"], z["p"], z["subj"], z["path"])
        assert (sA == sB).all() and (paA == paB).all()
        _, ysA, psA = subj_mean(yA, pA, sA); _, _, psB = subj_mean(yB, pB, sB)
        out["pipeline_shift"][a] = {"official": {"slice_f1": f1_macro_fast(yA, pA.argmax(1), 3), **subj_metrics(ysA, psA)},
                                    "reimplemented": {"slice_f1": f1_macro_fast(yB, pB.argmax(1), 3), **subj_metrics(ysA, psB)},
                                    "slice_agreement": float((pA.argmax(1) == pB.argmax(1)).mean()),
                                    "subject_agreement": float((psA.argmax(1) == psB.argmax(1)).mean()),
                                    "mean_abs_dprob": float(np.abs(pA - pB).mean())}
    return out


# ------------------------------------------------------------------ main
PARTS = {"auc": part_auc, "resolution": part_resolution, "sex": part_sex, "voxel": part_voxel,
         "ordinal": part_ordinal, "aggregation": part_aggregation, "external": part_external}


def main():
    os.makedirs(OUT, exist_ok=True)
    P = add_baselines(load_primary())
    for part in sys.argv[1:] or list(PARTS):
        Q = P if part in ("voxel", "ordinal") else {k: v for k, v in P.items() if not k.startswith("voxel")}
        r = PARTS[part](Q)
        json.dump(r, open(os.path.join(OUT, f"{part}.json"), "w"), indent=1, default=float)
        print(f"[{part}] written", flush=True)


if __name__ == "__main__":
    main()
