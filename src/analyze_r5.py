# -*- coding: utf-8 -*-
"""Round-5 analysis of the new training runs (run_r5.py) and of saved manifests.
  M3  seeds / partition: pooled OOF metrics for each training seed (same folds) and for a repeated partition;
      seed SD and split change reported separately; paired comparisons on seed-averaged slice probabilities with a
      subject bootstrap whose statistic is the mean over seeds of the per-seed F1 difference (subjects are the
      resampling unit; repeated predictions of one subject are never treated as independent)
  M5  nested two-stage evaluation: inside each outer training set, inner 3-fold out-of-fold network scores fit
      age+sex and age+sex+score logistic regressions (and a restricted cubic-spline age variant); both are scored
      on the untouched outer test subjects with the outer network's score; held-out AUC, Brier, log loss, paired
      subject-bootstrap Delta AUC
  M7  three-class leakage: macro F1 on the fixed evaluation slices, isolated vs leaky, per seed; paired effect
      with subject bootstrap of the seed-mean difference; seed SD reported separately
  M8  validation-only learning-rate sensitivity; learning curves; four-class split documentation (E1)
Output: results_r5/r5.json, figures/r5_learning_curves.png"""
import os, sys, json, glob, re
from collections import defaultdict
import numpy as np
from scipy import stats
from scipy.special import logit
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score
import statsmodels.api as sm
from patsy import dmatrix, build_design_matrices
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from analyze_cv import load, pooled, subject_agg, SHORT
from analyze_subject import f1_macro_fast
from data_cv import demographics, cohort_subjects, fold_split, nested_split, CLASSES

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R5 = os.path.join(HERE, "results_r5"); FD = os.path.join(HERE, "figures")
KEY = ["hybrid", "swin", "resnet", "swin_dense", "ghmoe_conv", "vit_tiny_conv"]
B = 5000
CLIP = 1e-4


def load_dir(d, pattern):
    R = defaultdict(dict)
    for f in glob.glob(os.path.join(d, pattern)):
        r = json.load(open(f))
        if r.get("val_only"):
            continue
        z = np.load(f.replace("_results.json", "_preds.npz")); r.update({k: z[k] for k in z.files})
        R[r["arch"]][r["fold"]] = r
    return {a: v for a, v in R.items() if len(v) == 5}


def class_picks(ys, seed=0, n=B):
    rng = np.random.default_rng(seed); idx = [np.where(ys == c)[0] for c in range(3)]
    return np.concatenate([rng.choice(ix, (n, len(ix))) for ix in idx], 1)


def run_metrics(runs):
    y, p, s = pooled(runs); S, ys, ps = subject_agg(y, p, s)
    return {"slice_f1": f1_macro_fast(y, p.argmax(1), 3), "subject_f1": float(f1_score(ys, ps.argmax(1), average="macro")),
            "subject_ba": float(balanced_accuracy_score(ys, ps.argmax(1))),
            "subject_auc01": float(roc_auc_score(ys > 0, 1 - ps[:, 0]))}, (y, p, s)


# ------------------------------------------------------------------ M3
def seeds_partition():
    base = load("t88m_age60")
    s1 = load_dir(os.path.join(R5, "seeds", "t88m_age60"), "*_s1_results.json")
    s2 = load_dir(os.path.join(R5, "seeds", "t88m_age60"), "*_s2_results.json")
    r1 = load_dir(os.path.join(R5, "partition", "t88m_age60"), "*_r1_results.json")
    out = {"models": {}, "comparisons": {}}
    P = {}
    for a in KEY:
        sets = [("seed0", base.get(a)), ("seed1", s1.get(a)), ("seed2", s2.get(a))]
        sets = [(n, r) for n, r in sets if r]
        if not sets:
            continue
        M = {}; P[a] = {}
        for n, r in sets:
            M[n], P[a][n] = run_metrics(r)
        res = {"per_seed": M, "n_seeds": len(sets)}
        if len(sets) > 1:
            for k in ("slice_f1", "subject_f1", "subject_ba", "subject_auc01"):
                v = [M[n][k] for n, _ in sets]
                res[f"{k}_seed_mean"] = float(np.mean(v)); res[f"{k}_seed_sd"] = float(np.std(v, ddof=1))
            # seed-averaged probabilities (one prediction per slice -> per subject)
            y0, _, s0 = P[a]["seed0"]
            pm = np.mean([P[a][n][1] for n, _ in sets], 0)
            for n, _ in sets:
                assert np.array_equal(P[a][n][2], s0)
            res["seed_ensemble_slice_f1"] = f1_macro_fast(y0, pm.argmax(1), 3)
        if r1.get(a):
            M1, _ = run_metrics(r1[a]); res["partition_r1"] = M1
            res["partition_change_slice_f1"] = M1["slice_f1"] - M["seed0"]["slice_f1"]
        out["models"][a] = res
    # paired comparisons over common seeds: Hybrid vs each, GH-MoE+conv vs ViT-Ti+conv
    pairs = [("hybrid", b) for b in ("swin", "resnet", "swin_dense")] + [("ghmoe_conv", "vit_tiny_conv"), ("ghmoe_conv", "resnet")]
    for a, b in pairs:
        if a not in P or b not in P:
            continue
        seeds = sorted(set(P[a]) & set(P[b]))
        y, _, s = P[a][seeds[0]]; S = np.unique(s); ys = np.array([y[s == u][0] for u in S])
        pos = {u: i for i, u in enumerate(S)}; SI = np.argsort([pos[u] for u in s], kind="stable").reshape(len(S), -1)
        pk = class_picks(ys)
        dper = {sd: f1_macro_fast(y, P[a][sd][1].argmax(1), 3) - f1_macro_fast(y, P[b][sd][1].argmax(1), 3) for sd in seeds}
        boots = []
        for k in pk:
            ix = SI[k].ravel()
            boots.append(np.mean([f1_macro_fast(y[ix], P[a][sd][1][ix].argmax(1), 3) - f1_macro_fast(y[ix], P[b][sd][1][ix].argmax(1), 3)
                                  for sd in seeds]))
        boots = np.array(boots); est = float(np.mean(list(dper.values())))
        out["comparisons"][f"{a}-{b}"] = {"seeds": seeds, "delta_per_seed": dper, "delta_seed_mean": est,
                                          "delta_seed_sd": float(np.std(list(dper.values()), ddof=1)) if len(seeds) > 1 else None,
                                          "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                          "ci90": [float(np.percentile(boots, 5)), float(np.percentile(boots, 95))],
                                          "p": float(min(1, 2 * min((1 + (boots <= 0).sum()) / (B + 1), (1 + (boots >= 0).sum()) / (B + 1))))}
        if r1.get(a) and r1.get(b):
            ya, pa, _ = pooled(r1[a]); yb, pb, _ = pooled(r1[b])
            out["comparisons"][f"{a}-{b}"]["partition_r1_delta"] = f1_macro_fast(ya, pa.argmax(1), 3) - f1_macro_fast(yb, pb.argmax(1), 3)
    return out


# ------------------------------------------------------------------ M5
def nested():
    demo = demographics(); subj, _, lab = cohort_subjects("t88m", "age60"); base = load("t88m_age60")
    nd = os.path.join(R5, "nested", "t88m_age60"); out = {}
    for a in ("hybrid", "resnet"):
        rows = []; complete = True
        for f in range(5):
            tr, va, te = fold_split(subj, lab, f)
            inner = {}
            for i in range(3):
                fn = os.path.join(nd, f"{a}_f{f}_i{i}_preds.npz")
                if not os.path.exists(fn):
                    complete = False; break
                z = np.load(fn); S, ys, ps = subject_agg(z["y"], z["p"], z["subj"])
                inner.update({u: 1 - q[0] for u, q in zip(S, ps)})
            if not complete:
                break
            assert set(inner) == set(tr + va)
            r = base[a][f]; S, ys, ps = subject_agg(r["y"], r["p"], r["subj"]); outer = {u: 1 - q[0] for u, q in zip(S, ps)}
            def X(ss, score):
                age = demo.loc[ss, "Age"].values.astype(float); fem = (demo.loc[ss, "M/F"] == "F").values.astype(float)
                cols = [(age - 75) / 10, fem]
                if score is not None:
                    cols.append(logit(np.clip([score[u] for u in ss], CLIP, 1 - CLIP)))
                return sm.add_constant(np.column_stack(cols), has_constant="add"), age, fem
            trs = sorted(tr + va); ytr = np.array([lab[u] > 0 for u in trs], int); yte = np.array([lab[u] > 0 for u in te], int)
            X0, agetr, femtr = X(trs, None); X1, _, _ = X(trs, inner)
            T0, agete, femte = X(te, None); T1, _, _ = X(te, outer)
            m0 = sm.Logit(ytr, X0).fit(disp=0); m1 = sm.Logit(ytr, X1).fit(disp=0)
            # prespecified nonlinear age: natural cubic spline, 3 df, knots from the outer-training ages only
            ds = dmatrix("cr(age, df=3) - 1", {"age": agetr}, return_type="matrix")
            S0 = np.column_stack([np.ones(len(trs)), np.asarray(ds), femtr]); S1 = np.column_stack([S0, X1[:, -1]])
            dte = np.asarray(build_design_matrices([ds.design_info], {"age": agete})[0])
            U0 = np.column_stack([np.ones(len(te)), dte, femte]); U1 = np.column_stack([U0, T1[:, -1]])
            n0 = sm.Logit(ytr, S0).fit(disp=0, method="bfgs", maxiter=2000); n1 = sm.Logit(ytr, S1).fit(disp=0, method="bfgs", maxiter=2000)
            for u, y_, p0, p1, q0, q1, sc in zip(te, yte, m0.predict(T0), m1.predict(T1), n0.predict(U0), n1.predict(U1), T1[:, -1]):
                rows.append((u, y_, p0, p1, q0, q1, sc))
            if f == 0:
                coef = {"linear_age_sex_score": {"params": m1.params.tolist(), "ci95": m1.conf_int().tolist(),
                                                 "names": ["const", "age_per10y", "female", "logit_score"]}}
        if not complete:
            out[a] = {"complete": False}; continue
        u, y, p0, p1, q0, q1, sc = map(np.array, zip(*rows)); y = y.astype(int)
        def summ(p):
            p = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
            return {"auc": float(roc_auc_score(y, p)), "brier": float(np.mean((p - y) ** 2)),
                    "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))}
        res = {"complete": True, "n": int(len(y)), "age_sex": summ(p0), "age_sex_score": summ(p1),
               "spline_age_sex": summ(q0), "spline_age_sex_score": summ(q1), "score_alone_auc": float(roc_auc_score(y, sc)),
               "fold0_coefficients": coef}
        rng = np.random.default_rng(0); idx = [np.where(y == c)[0] for c in (0, 1)]; d, dq, db = [], [], []
        for _ in range(B):
            k = np.concatenate([rng.choice(ix, len(ix)) for ix in idx])
            d.append(roc_auc_score(y[k], p1[k]) - roc_auc_score(y[k], p0[k]))
            dq.append(roc_auc_score(y[k], q1[k]) - roc_auc_score(y[k], q0[k]))
            db.append(np.mean((p1[k] - y[k]) ** 2) - np.mean((p0[k] - y[k]) ** 2))
        for nm, v, e in (("delta_auc_linear", d, res["age_sex_score"]["auc"] - res["age_sex"]["auc"]),
                         ("delta_auc_spline", dq, res["spline_age_sex_score"]["auc"] - res["spline_age_sex"]["auc"]),
                         ("delta_brier_linear", db, res["age_sex_score"]["brier"] - res["age_sex"]["brier"])):
            v = np.array(v); res[nm] = {"estimate": float(e), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
        out[a] = res
    return out


# ------------------------------------------------------------------ M7
def leak3():
    d = os.path.join(R5, "leak3", "kag_age60"); out = {}
    for a in ("resnet", "hybrid"):
        per = {}
        for f in glob.glob(os.path.join(d, f"{a}_leak-*_results.json")):
            r = json.load(open(f)); z = np.load(f.replace("_results.json", "_preds.npz"))
            per.setdefault(r["seed_rep"], {})[r["leak"]] = (z["y"], z["p"], z["subj"], r)
        seeds = sorted(sd for sd, v in per.items() if len(v) == 2)
        if not seeds:
            continue
        y, _, s = per[seeds[0]]["isolated"][:3]
        for sd in seeds:
            assert np.array_equal(per[sd]["leaky"][2], s) and np.array_equal(per[sd]["isolated"][2], s)
        S = np.unique(s); ys = np.array([y[s == u][0] for u in S])
        pos = {u: i for i, u in enumerate(S)}; SI = np.argsort([pos[u] for u in s], kind="stable").reshape(len(S), -1)
        f1 = {c: {sd: f1_macro_fast(y, per[sd][c][1].argmax(1), 3) for sd in seeds} for c in ("isolated", "leaky")}
        sf1 = {c: {sd: float(f1_score(ys, subject_agg(y, per[sd][c][1], s)[2].argmax(1), average="macro")) for sd in seeds}
               for c in ("isolated", "leaky")}
        boots = []
        for k in class_picks(ys):
            ix = SI[k].ravel()
            boots.append(np.mean([f1_macro_fast(y[ix], per[sd]["leaky"][1][ix].argmax(1), 3) -
                                  f1_macro_fast(y[ix], per[sd]["isolated"][1][ix].argmax(1), 3) for sd in seeds]))
        diff = [f1["leaky"][sd] - f1["isolated"][sd] for sd in seeds]
        man = per[seeds[0]]["leaky"][3]["split"]
        out[a] = {"seeds": seeds, "slice_f1": f1, "subject_f1": sf1, "delta_per_seed": diff,
                  "delta_mean": float(np.mean(diff)), "delta_seed_sd": float(np.std(diff, ddof=1)) if len(diff) > 1 else None,
                  "ci95_subject_bootstrap": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                  "n_eval_subjects": int(len(S)), "n_eval_slices": int(len(y)),
                  "train_slices_per_class": man.get("train_slices_per_class"),
                  "eval_subjects_in_train_leaky": man.get("test_subjects_also_in_train"),
                  "best_epochs": {c: [per[sd][c][3]["best_epoch"] for sd in seeds] for c in ("isolated", "leaky")}}
    return out


# ------------------------------------------------------------------ M8
def hp():
    base = load("t88m_age60"); d = os.path.join(R5, "hp", "t88m_age60"); out = {}
    for a in ("hybrid", "swin", "resnet", "swin_dense"):
        res = {"x1": [base[a][f]["best_val_f1"] for f in range(3)]}
        for m in (0.3, 3.0):
            v = []
            for f in range(3):
                fn = os.path.join(d, f"{a}_f{f}_lr{m:g}_results.json")
                if os.path.exists(fn):
                    v.append(json.load(open(fn))["best_val_f1"])
            res[f"x{m:g}"] = v
        res["mean"] = {k: float(np.mean(v)) if len(v) == 3 else None for k, v in res.items() if k.startswith("x")}
        ok = {k: v for k, v in res["mean"].items() if v is not None}
        res["best_by_validation"] = max(ok, key=ok.get) if ok else None
        out[a] = res
    return out


def learning_curves():
    base = load("t88m_age60")
    fig, ax = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    for j, a in enumerate(("hybrid", "swin", "resnet", "ghmoe_conv")):
        for f in range(5):
            h = base[a][f]["history"]; e = [x["epoch"] for x in h]
            ax[0, j].plot(e, [x["train_loss"] for x in h], lw=1.2, label=f"fold {f}")
            ax[1, j].plot(e, [x["val_f1_macro"] for x in h], lw=1.2)
            ax[1, j].scatter([base[a][f]["best_epoch"]], [base[a][f]["best_val_f1"]], s=18, zorder=3)
        ax[0, j].set_title(SHORT[a], fontsize=12); ax[1, j].set_xlabel("epoch", fontsize=11)
        for r in range(2):
            ax[r, j].grid(alpha=0.3); ax[r, j].tick_params(labelsize=10)
    ax[0, 0].set_ylabel("training loss", fontsize=11); ax[1, 0].set_ylabel("validation slice macro F1", fontsize=11)
    ax[0, 0].legend(fontsize=9)
    fig.suptitle("Learning curves, primary experiment (dots: selected checkpoint; validation = 24 subjects per fold)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FD, "r5_learning_curves.png"), dpi=200); plt.close(fig)


def four_class_split():
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "results_subject", "oasis_hybrid_s*_results.json"))):
        r = json.load(open(f)); m = r["split"]
        out[str(r["seed"])] = {"caps_train_val_test_per_class": m.get("caps"),
                               "per_class": {c: {k: {"subjects": v["n_subjects"], "slices": v["n_slices"]} for k, v in d.items()}
                                             for c, d in m["per_class"].items()}}
    # session / acquisition isolation: every file of a subject (all sessions, all mpr-k) lands in one split
    sys.path.insert(0, os.path.dirname(__file__))
    from data_subject import build_subject_split
    iso = {}
    for sd in range(3):
        _, items, _ = build_subject_split(os.path.join(HERE, "data", "oasis"), sd)
        where = defaultdict(set); sessions = defaultdict(set)
        for k, v in items.items():
            for p, _ in v:
                b = os.path.basename(p); s = b[:9]; where[s].add(k); sessions[s].add(re.search(r"_MR(\d)", b).group(1))
        iso[str(sd)] = {"subjects_in_more_than_one_split": int(sum(len(v) > 1 for v in where.values())),
                        "subjects_with_two_sessions_in_sample": int(sum(len(v) > 1 for v in sessions.values()))}
    return {"splits": out, "isolation": iso,
            "absent_class_rule": "validation macro F1 for checkpoint selection averages over the classes present in "
                                 "the validation split (train_subject.val_macro_f1: labels = unique(y)), so the Moderate "
                                 "class, absent from validation, does not enter checkpoint selection; test macro F1 "
                                 "averages over all four classes"}


def main():
    out = {"seeds_partition": seeds_partition(), "nested": nested(), "leak3": leak3(), "hp": hp(),
           "four_class": four_class_split()}
    learning_curves()
    json.dump(out, open(os.path.join(R5, "r5.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
