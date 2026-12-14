# -*- coding: utf-8 -*-
"""Round-5 non-neural baselines (M8) on the primary cohort and the same subject folds (CPU only).
Every fitted transformation (standardisation, PCA, regularisation strength) is fitted inside the outer-training
subjects of each fold; the regularisation strength is chosen by an inner subject-grouped 3-fold CV on those
subjects (macro F1). Class weights are balanced, matching the networks.
  morpho        multinomial L2 logistic regression on the OASIS morphometrics nWBV and eTIV (subject level)
  morpho_age    the same plus age and sex (reference only: age and sex are not image features)
  voxel_lr      slice level: band slices down-sampled to 52 x 44 (4-pixel block mean of the 208 x 176 PNG),
                standardised, PCA to 100 components, multinomial L2 logistic regression
  voxel_svm     the same features, linear SVM (one-vs-rest, Platt-free: decision scores -> softmax for AUC)
Slice-level models are scored at slice level (macro F1, the declared endpoint) and at subject level (mean of the
27 probability vectors). Output: results_r5/baselines.json"""
import os, sys, json, glob
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from data_cv import cohort_subjects, fold_split, demographics

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CS = (0.001, 0.01, 0.1, 1.0)


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def load_slices(files):
    X, S = [], []
    for s, fl in files.items():
        for p in fl:
            a = np.asarray(Image.open(p), np.float32) / 255.0                       # 208 x 176
            X.append(a.reshape(52, 4, 44, 4).mean((1, 3)).ravel()); S.append(s)
    return np.array(X, np.float32), np.array(S)


def make(kind, C):
    if kind == "voxel_lr":
        return make_pipeline(StandardScaler(), PCA(100, random_state=0),
                             LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
    if kind == "voxel_svm":
        return make_pipeline(StandardScaler(), PCA(100, random_state=0),
                             LinearSVC(C=C, class_weight="balanced", max_iter=20000))
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def proba(model, X):
    return model.predict_proba(X) if hasattr(model[-1], "predict_proba") else softmax(model.decision_function(X))


def fit_tuned(kind, X, y, g):
    best = (-1, None)
    for C in CS:
        cv = StratifiedGroupKFold(3, shuffle=True, random_state=0); sc = []
        for a, b in cv.split(X, y, g):
            m = make(kind, C).fit(X[a], y[a]); sc.append(f1_score(y[b], m.predict(X[b]), average="macro"))
        if np.mean(sc) > best[0]:
            best = (np.mean(sc), C)
    return make(kind, best[1]).fit(X, y), best[1]


def scores(y, p, s):
    out = {}
    if s is not None:
        out.update({"slice_f1_macro": float(f1_score(y, p.argmax(1), average="macro"))})
        S = np.unique(s); ys = np.array([y[s == u][0] for u in S]); ps = np.stack([p[s == u].mean(0) for u in S])
    else:
        ys, ps = y, p
    out.update({"subject_f1_macro": float(f1_score(ys, ps.argmax(1), average="macro")),
                "subject_balanced_accuracy": float(balanced_accuracy_score(ys, ps.argmax(1))),
                "subject_auc_cdr0_vs_rest": float(roc_auc_score(ys > 0, 1 - ps[:, 0])),
                "subject_auc_ovr": [float(roc_auc_score(ys == k, ps[:, k])) for k in range(3)]})
    return out


def main():
    subj, files, lab = cohort_subjects("t88m", "age60"); demo = demographics()
    X, S = load_slices(files); Y = np.array([lab[s] for s in S])
    feats = {"morpho": ["nWBV", "eTIV"], "morpho_age": ["nWBV", "eTIV", "Age", "female"]}
    demo = demo.assign(female=(demo["M/F"] == "F").astype(float))
    res = {}
    for kind in ("morpho", "morpho_age", "voxel_lr", "voxel_svm"):
        yy, pp, ss, Cs = [], [], [], []
        for f in range(5):
            tr, va, te = fold_split(subj, lab, f); tr = tr + va
            if kind.startswith("morpho"):
                Xtr = demo.loc[tr, feats[kind]].values.astype(float); ytr = np.array([lab[s] for s in tr])
                m, C = fit_tuned(kind, Xtr, ytr, np.array(tr))
                pp.append(proba(m, demo.loc[te, feats[kind]].values.astype(float))); yy += [lab[s] for s in te]
            else:
                a = np.isin(S, tr); b = np.isin(S, te)
                m, C = fit_tuned(kind, X[a], Y[a], S[a])
                pp.append(proba(m, X[b])); yy += list(Y[b]); ss += list(S[b])
            Cs.append(C); print(kind, f, C, flush=True)
        r = scores(np.array(yy), np.concatenate(pp), np.array(ss) if ss else None); r["C_per_fold"] = Cs
        res[kind] = r; print(kind, r, flush=True)
    os.makedirs(os.path.join(HERE, "results_r5"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results_r5", "baselines.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
