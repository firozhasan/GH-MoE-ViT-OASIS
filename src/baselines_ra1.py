# -*- coding: utf-8 -*-
"""Non-neural baselines, revision run: identical folds, features and tuning as src/baselines_r5.py, but every model's
out-of-fold predictions are saved, so that the baselines can enter the paired subject-bootstrap comparisons
(Reviewer 2.5), plus two ordinal baselines (Reviewer 2.4).
  voxel_lr / voxel_svm / morpho / morpho_age   as in baselines_r5.py (re-run; values must reproduce)
  voxel_ord     the same 100 PCA voxel features, L2-regularised cumulative-logit (proportional-odds) model
  morpho_ord    nWBV + eTIV, the same ordinal model
The ordinal model uses class-balanced sample weights, matching the class-weighted networks; its regularisation
strength is tuned by the same inner subject-grouped 3-fold CV (macro F1) inside each outer-training fold.
Output: results_ra1/baselines/<kind>_preds.npz (y, p, subj, path) and results_ra1/baselines/baselines.json"""
import os, sys, json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, os.path.dirname(__file__))
import baselines_r5 as b5
from data_cv import cohort_subjects, fold_split, demographics

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "results_ra1", "baselines")


class OrdinalLogit(BaseEstimator, ClassifierMixin):
    """Proportional-odds model P(y > k | x) = sigmoid(x.w - t_k), k = 0..K-2, t increasing (t_k = t_0 + sum exp(d)),
    L2 penalty 1/(2C)|w|^2, class-balanced sample weights; fitted by L-BFGS on the exact gradient."""

    def __init__(self, C=1.0, K=3):
        self.C, self.K = C, K

    def _unpack(self, th, d):
        w = th[:d]; t = np.cumsum(np.concatenate([th[d:d + 1], np.exp(th[d + 1:])]))
        return w, t

    def _cum(self, X, w, t):
        return expit(X @ w[:, None] - t[None])                       # (n, K-1) = P(y > k)

    def _probs(self, q):
        n = len(q); P = np.empty((n, self.K))
        P[:, 0] = 1 - q[:, 0]
        for k in range(1, self.K - 1):
            P[:, k] = q[:, k - 1] - q[:, k]
        P[:, -1] = q[:, -1]
        return np.clip(P, 1e-12, 1)

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, int); n, d = X.shape; K = self.K
        sw = compute_sample_weight("balanced", y); sw = sw / sw.mean()

        def f(th):
            w, t = self._unpack(th, d); q = self._cum(X, w, t); P = self._probs(q)
            ll = np.log(P[np.arange(n), y])
            loss = -(sw * ll).sum() / n + (w @ w) / (2 * self.C * n)
            # gradient: dP/dq for each class, dq/dz = q(1-q)
            g_q = np.zeros((n, K - 1)); inv = sw / P[np.arange(n), y] / n
            for k in range(K - 1):
                # P[:, k] depends on +(-q_k) through class k (k=0: 1-q0; else q_{k-1}-q_k), class k+1 on +q_k
                g_q[:, k] = -inv * ((y == k).astype(float) * -1 + (y == k + 1).astype(float) * 1)
            s = q * (1 - q) * g_q                                    # d loss / d z_k, z_k = x.w - t_k
            gw = X.T @ s.sum(1) + w / (self.C * n)
            gt = -s.sum(0)                                           # d loss / d t_k
            # chain rule for t = cumsum([a, exp(b1), ...])
            ga = gt.sum(); gb = np.array([gt[j:].sum() * np.exp(th[d + j]) for j in range(1, K - 1)])
            return loss, np.concatenate([gw, [ga], gb])

        th0 = np.concatenate([np.zeros(d), [-0.5], np.zeros(K - 2)])
        r = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        self.w_, self.t_ = self._unpack(r.x, d); self.classes_ = np.arange(K); self.n_iter_ = r.nit
        return self

    def predict_proba(self, X):
        return self._probs(self._cum(np.asarray(X, float), self.w_, self.t_))

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


_make_r5 = b5.make


def make(kind, C):
    if kind == "voxel_ord":
        return make_pipeline(StandardScaler(), PCA(100, random_state=0), OrdinalLogit(C=C))
    if kind == "morpho_ord":
        return make_pipeline(StandardScaler(), OrdinalLogit(C=C))
    return _make_r5(kind, C)


b5.make = make                                                       # fit_tuned() looks the factory up at call time


def main():
    os.makedirs(OUT, exist_ok=True)
    subj, files, lab = cohort_subjects("t88m", "age60"); demo = demographics()
    X, S = b5.load_slices(files); Y = np.array([lab[s] for s in S])
    paths = np.array([os.path.basename(p) for s in files for p in files[s]])
    demo = demo.assign(female=(demo["M/F"] == "F").astype(float))
    feats = {"morpho": ["nWBV", "eTIV"], "morpho_age": ["nWBV", "eTIV", "Age", "female"], "morpho_ord": ["nWBV", "eTIV"]}
    res = {}
    kinds = sys.argv[1:] or ["voxel_lr", "voxel_svm", "voxel_ord", "morpho", "morpho_age", "morpho_ord"]
    for kind in kinds:
        yy, pp, ss, pa, Cs = [], [], [], [], []
        for f in range(5):
            tr, va, te = fold_split(subj, lab, f); tr = tr + va
            if kind.startswith("morpho"):
                Xtr = demo.loc[tr, feats[kind]].values.astype(float); ytr = np.array([lab[s] for s in tr])
                m, C = b5.fit_tuned(kind, Xtr, ytr, np.array(tr))
                pp.append(b5.proba(m, demo.loc[te, feats[kind]].values.astype(float)))
                yy += [lab[s] for s in te]; ss += list(te); pa += list(te)
            else:
                a = np.isin(S, tr); b = np.isin(S, te)
                m, C = b5.fit_tuned(kind, X[a], Y[a], S[a])
                pp.append(b5.proba(m, X[b])); yy += list(Y[b]); ss += list(S[b]); pa += list(paths[b])
            Cs.append(C); print(kind, f, C, flush=True)
        y_, p_, s_ = np.array(yy), np.concatenate(pp), np.array(ss)
        r = b5.scores(y_, p_, None if kind.startswith("morpho") else s_); r["C_per_fold"] = Cs
        np.savez_compressed(os.path.join(OUT, f"{kind}_preds.npz"), y=y_, p=p_, subj=s_, path=np.array(pa))
        res[kind] = r; print(kind, json.dumps(r), flush=True)
    fn = os.path.join(OUT, "baselines.json")
    old = json.load(open(fn)) if os.path.exists(fn) else {}
    old.update(res); json.dump(old, open(fn, "w"), indent=1)


if __name__ == "__main__":
    main()
