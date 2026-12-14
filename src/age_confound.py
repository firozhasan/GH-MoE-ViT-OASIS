# -*- coding: utf-8 -*-
"""Age confound in the community OASIS-1 slice set (reviewer concern 3).

  1. age / sex / CDR / MMSE per class, and per class within each split of the earlier subject-isolated protocol
  2. how the community set labels subjects without a CDR
  3. within Non-Demented test subjects of the earlier four-class models: Spearman correlation between age and
     the predicted probability of any dementia class (a model that recognises disease, not age, should show none)
  4. an age-only classifier (multinomial logistic regression on age, subject level) in the same 5-fold
     subject-level CV as src/data_cv.py, for the all-ages cohort and for the age >= 60 cohort
Output: results_cv/age_confound.json"""
import os, sys, json, glob
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from data_cv import demographics, cohort_subjects, fold_split, CLASSES

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KAG_CLASSES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]


def describe(ages):
    a = np.asarray(ages, float)
    return {"n": int(len(a)), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max()), "n_lt60": int((a < 60).sum())}


def age_only_cv(dataset, cohort, n_folds=5):
    subj, _, lab = cohort_subjects(dataset, cohort)
    demo = demographics()
    yt, pp = [], []
    for f in range(n_folds):
        tr, va, te = fold_split(subj, lab, f)
        tr = tr + va                                   # no early stopping needed
        Xtr = demo.loc[tr, ["Age"]].values; ytr = np.array([lab[s] for s in tr])
        clf = LogisticRegression(max_iter=2000).fit((Xtr - 70) / 10, ytr)
        pp.append(clf.predict_proba((demo.loc[te, ["Age"]].values - 70) / 10)); yt += [lab[s] for s in te]
    yt = np.array(yt); P = np.concatenate(pp); yp = P.argmax(1)
    return {"n_subjects": int(len(yt)), "f1_macro": float(f1_score(yt, yp, average="macro")),
            "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
            "roc_auc_macro": float(roc_auc_score(np.eye(3)[yt], P, average="macro", multi_class="ovr")),
            "auc_cdr0_vs_rest": float(roc_auc_score(yt > 0, 1 - P[:, 0]))}


def main():
    demo = demographics()
    out = {"per_class": {}, "per_split": {}, "no_cdr_labelling": {}, "nd_age_vs_pdem": {}, "age_only": {}}
    by_cls = {}
    for c in KAG_CLASSES:
        s = sorted({os.path.basename(p)[:9] for p in glob.glob(os.path.join(HERE, "data", "oasis", c, "*.jpg"))})
        by_cls[c] = s
        d = demo.loc[s]
        out["per_class"][c] = {"age": describe(d["Age"]), "female": int((d["M/F"] == "F").sum()),
                               "cdr_missing": int(d["CDR"].isna().sum()),
                               "cdr_counts": {str(k): int(v) for k, v in d["CDR"].value_counts(dropna=False).items()},
                               "mmse_mean": float(d["MMSE"].mean()) if d["MMSE"].notna().any() else None}
    nd = demo.loc[by_cls["NonDemented"]]
    out["no_cdr_labelling"] = {"n_nd": len(nd), "n_nd_cdr_missing": int(nd["CDR"].isna().sum()),
                               "age_of_cdr_missing": describe(nd.loc[nd["CDR"].isna(), "Age"]),
                               "n_nd_cdr0": int((nd["CDR"] == 0).sum()),
                               "age_of_nd_cdr0": describe(nd.loc[nd["CDR"] == 0, "Age"]),
                               "n_nd_age60": int((nd["Age"] >= 60).sum()),
                               "n_official_total": int(len(demo)),
                               "n_official_not_in_community_set": int(len(set(demo.index) - set(sum(by_cls.values(), []))))}
    # per split of the earlier subject-isolated protocol (results_subject, seeds 0-2)
    for f in sorted(glob.glob(os.path.join(HERE, "results_subject", "oasis_hybrid_s*_results.json"))):
        r = json.load(open(f)); sd = str(r["seed"])
        out["per_split"][sd] = {c: {k: describe(demo.loc[v["subjects"], "Age"]) if v["subjects"] else None
                                    for k, v in r["split"]["per_class"][c].items()} for c in KAG_CLASSES}
    # within-ND correlation of age with P(any dementia class), earlier four-class models
    iN = KAG_CLASSES.index("NonDemented")
    for f in sorted(glob.glob(os.path.join(HERE, "results_subject", "oasis_*_preds.npz"))):
        arch = os.path.basename(f)[6:].rsplit("_s", 1)[0]
        z = np.load(f); y, P, subj = z["y"], z["p"], z["subj"]
        cls = json.load(open(f.replace("_preds.npz", "_results.json")))["classes"]
        k = cls.index("NonDemented")
        rows = [(demo.loc[s, "Age"], 1 - P[subj == s][:, k].mean()) for s in np.unique(subj[y == k])]
        out["nd_age_vs_pdem"].setdefault(arch, []).append(rows)
    summ = {}
    for arch, seeds in out["nd_age_vs_pdem"].items():
        rows = np.array(sum(seeds, []))
        rho, p = stats.spearmanr(rows[:, 0], rows[:, 1])
        young, old = rows[rows[:, 0] < 60, 1], rows[rows[:, 0] >= 60, 1]
        summ[arch] = {"n_subject_obs": int(len(rows)), "spearman_rho": float(rho), "p": float(p),
                      "pdem_age_lt60": float(young.mean()), "pdem_age_ge60": float(old.mean()),
                      "mannwhitney_p": float(stats.mannwhitneyu(young, old).pvalue)}
    out["nd_age_vs_pdem"] = summ
    for co in ("all", "age60"):
        out["age_only"]["kag_" + co] = age_only_cv("kag", co)
    if os.path.exists(os.path.join(HERE, "data", "oasis_t88", "done_disc12.txt")):
        out["age_only"]["t88m_age60"] = age_only_cv("t88m", "age60")
        s, _, lab = cohort_subjects("t88m", "age60"); d = demo.loc[s]
        out["t88_cohort"] = {c: {"age": describe(d.loc[[x for x in s if lab[x] == i], "Age"]),
                                 "female": int((d.loc[[x for x in s if lab[x] == i], "M/F"] == "F").sum()),
                                 "mmse_mean": float(d.loc[[x for x in s if lab[x] == i], "MMSE"].mean())}
                             for i, c in enumerate(CLASSES)}
    os.makedirs(os.path.join(HERE, "results_cv"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results_cv", "age_confound.json"), "w"), indent=2)
    print(json.dumps({k: out[k] for k in ("no_cdr_labelling", "nd_age_vs_pdem", "age_only")}, indent=1))
    for c, v in out["per_class"].items():
        print(c, v["age"], v["cdr_missing"])


if __name__ == "__main__":
    main()
