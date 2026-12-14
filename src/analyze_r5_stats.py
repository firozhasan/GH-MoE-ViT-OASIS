# -*- coding: utf-8 -*-
"""Round-5 reanalysis of the saved primary out-of-fold predictions (no retraining; CPU only).
  B1  subject-level staging (mean of each subject's 27 probability vectors): 3-class macro F1, balanced accuracy,
      3x3 confusion matrix, per-class sensitivity / precision, subject-bootstrap 95 % percentile CIs
  B2  binary CDR 0 vs > 0 subject AUC and per-class one-vs-rest subject AUCs, with CIs
  C4  documented bootstrap: B = 10 000 class-stratified subject-cluster replicates, percentile intervals,
      add-one two-sided p-values, TOST by percentile-interval inversion, Monte-Carlo stability over 5 seeds
  C5  simultaneous (max-T) and Bonferroni one-sided 95 % upper bounds for the six-comparison ablation family
  I1  reference baselines: chance macro F1 (uniform, prior-matched, majority), fold-wise prior-only Brier on held-out
      subjects (sum-over-classes convention), classwise ECE
  D3  age distribution, standardised differences, sex-stratified subject-level performance with CIs
  D4  cohort flow from the demographic file and per-fold counts
Output: results_r5/stats.json, figures/r5_*.png"""
import os, sys, json
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, confusion_matrix
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from analyze_cv import load, pooled, subject_agg, FAMILIES, MAIN, ABL, REG, SHORT, LABEL, temperature, softmax, ece
from analyze_subject import f1_macro_fast, holm
from data_cv import demographics, cohort_subjects, fold_split, CLASSES

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "results_r5"); FD = os.path.join(HERE, "figures")
B = 10_000
MC_SEEDS = (0, 1, 2, 3, 4)
MARGINS = (0.03, 0.05)
ABL6 = [("hybrid", "swin_dense"), ("hybrid", "hybrid_nogate"), ("hybrid", "hybrid_dense"),
        ("hybrid", "hybrid_nofusion"), ("hybrid", "hybrid_nomonitor"), ("ghmoe_conv", "vit_tiny_conv")]


# ------------------------------------------------------------------ bootstrap machinery
def subject_picks(ys, seed, n=B):
    """class-stratified subject resampling -> (n, n_subjects) indices into the subject array."""
    rng = np.random.default_rng(seed); idx = [np.where(ys == c)[0] for c in range(3)]
    return np.concatenate([rng.choice(ix, (n, len(ix))) for ix in idx], 1)


def slice_index(s, S):
    """for each subject (in S order) the slice indices; equal 27 per subject -> (n_subj, 27)."""
    pos = {u: i for i, u in enumerate(S)}; order = np.argsort([pos[u] for u in s], kind="stable")
    return order.reshape(len(S), -1)


def f1_batch(y, yp, picks_sl):
    """macro F1 for every bootstrap replicate; picks_sl: (n, m) slice indices (processed in chunks)."""
    C = 3; code_all = (y * C + yp).astype(np.int8)
    cm = np.concatenate([np.stack([(code_all[picks_sl[i:i + 500]] == k).sum(1) for k in range(C * C)], 1)
                         for i in range(0, len(picks_sl), 500)]).reshape(-1, C, C).astype(float)
    tp = np.diagonal(cm, axis1=1, axis2=2); fp = cm.sum(1) - tp; fn = cm.sum(2) - tp
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0).mean(1)


def p_two_sided(d):
    """add-one bootstrap p-value of H0: delta = 0 by test inversion of the percentile interval; replicates equal to
    zero count in both tails (conservative); never below 2 / (B + 1)."""
    n = len(d)
    return float(min(1.0, 2 * min((1 + (d <= 0).sum()) / (n + 1), (1 + (d >= 0).sum()) / (n + 1))))


def p_tost(d, m):
    """TOST by inversion of the percentile interval: equivalence at level a iff the (1 - 2a) percentile interval lies
    inside (-m, m); p = max of the two add-one one-sided tail proportions."""
    n = len(d)
    return float(max((1 + (d <= -m).sum()) / (n + 1), (1 + (d >= m).sum()) / (n + 1)))


# ------------------------------------------------------------------ B1 / B2 subject-level staging
def subject_metrics(ys, ps):
    yp = ps.argmax(1)
    cm = confusion_matrix(ys, yp, labels=[0, 1, 2])
    sens = cm.diagonal() / cm.sum(1).clip(1); prec = cm.diagonal() / cm.sum(0).clip(1)
    ovr = [roc_auc_score(ys == k, ps[:, k]) for k in range(3)]
    return {"f1_macro": float(f1_score(ys, yp, labels=[0, 1, 2], average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(ys, yp)), "accuracy": float((yp == ys).mean()),
            "confusion": cm.tolist(), "sensitivity": sens.tolist(), "precision": prec.tolist(),
            "auc_ovr": ovr, "auc_cdr0_vs_rest": float(roc_auc_score(ys > 0, 1 - ps[:, 0]))}


def subject_boot(ys, ps, picks):
    keys = ("f1_macro", "balanced_accuracy", "auc_cdr0_vs_rest", "sens0", "sens1", "sens2", "prec0", "prec1",
            "prec2", "auc_ovr0", "auc_ovr1", "auc_ovr2")
    V = {k: [] for k in keys}
    for k in picks[:2000] if len(picks) > 2000 else picks:          # AUCs are slow: 2 000 replicates suffice
        y, p = ys[k], ps[k]; yp = p.argmax(1)
        cm = np.bincount(y * 3 + yp, minlength=9).reshape(3, 3)
        V["f1_macro"].append(f1_macro_fast(y, yp, 3))
        V["balanced_accuracy"].append(np.mean(cm.diagonal() / cm.sum(1).clip(1)))
        V["auc_cdr0_vs_rest"].append(roc_auc_score(y > 0, 1 - p[:, 0]))
        for c in range(3):
            V[f"sens{c}"].append(cm[c, c] / max(cm[c].sum(), 1)); V[f"prec{c}"].append(cm[c, c] / max(cm[:, c].sum(), 1))
            V[f"auc_ovr{c}"].append(roc_auc_score(y == c, p[:, c]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in V.items()}


# ------------------------------------------------------------------ I1 reference baselines
def chance_baselines(y_slice, ys, folds):
    rng = np.random.default_rng(0); pri = np.bincount(ys, minlength=3) / len(ys)
    sim = lambda yy, probs: np.mean([f1_macro_fast(yy, rng.choice(3, len(yy), p=probs), 3) for _ in range(2000)])
    out = {"class_priors": pri.tolist(),
           "macro_f1_uniform_random_slice": float(sim(y_slice, np.ones(3) / 3)),
           "macro_f1_uniform_random_subject": float(sim(ys, np.ones(3) / 3)),
           "macro_f1_prior_random_slice": float(sim(y_slice, pri)),
           "macro_f1_majority": float(f1_score(ys, np.zeros_like(ys), average="macro", labels=[0, 1, 2], zero_division=0)),
           "brier_prior_fullcohort_sum_convention": float(((pri[None] - np.eye(3)[ys]) ** 2).sum(1).mean())}
    # operational prior-only model: priors from each training fold (train + val subjects), scored on its test subjects
    br, ll = [], []
    for tr, te, lab in folds:
        p = np.bincount([lab[s] for s in tr], minlength=3) / len(tr)
        yt = np.array([lab[s] for s in te])
        br += list(((p[None] - np.eye(3)[yt]) ** 2).sum(1)); ll += list(-np.log(p[yt]))
    out["brier_prior_foldwise_heldout"] = float(np.mean(br)); out["logloss_prior_foldwise_heldout"] = float(np.mean(ll))
    out["brier_convention"] = "sum over the three classes of squared error, averaged over items (range 0-2)"
    return out


def classwise_ece(y, p, n_bins=15):
    e = []
    for k in range(p.shape[1]):
        conf = p[:, k]; hit = (y == k).astype(float)
        bins = np.minimum((conf * n_bins).astype(int), n_bins - 1); s = 0.0
        for b in range(n_bins):
            m = bins == b
            if m.any():
                s += m.mean() * abs(hit[m].mean() - conf[m].mean())
        e.append(s)
    return float(np.mean(e)), [float(v) for v in e]


def brier(y, p):
    return float(((p - np.eye(3)[y]) ** 2).sum(1).mean())


# ------------------------------------------------------------------ main
def main():
    os.makedirs(OUT, exist_ok=True)
    R = load("t88m_age60"); archs = [a for a in MAIN + ABL + REG if a in R]
    P = {a: pooled(R[a]) for a in archs}
    y, _, s = P["hybrid"]; S = np.unique(s); ys = np.array([y[s == u][0] for u in S])
    SI = slice_index(s, S)
    demo = demographics()
    res = {"n_boot": B, "mc_seeds": list(MC_SEEDS), "subject": {}, "families": {}, "simultaneous": {}}

    # ---- B1/B2
    picks0 = subject_picks(ys, 0)
    for a in archs:
        _, ps_ = subject_agg(*P[a])[1:]
        M = subject_metrics(ys, ps_); M["ci95"] = subject_boot(ys, ps_, picks0)
        res["subject"][a] = M

    # ---- C4 difference tests + TOST with MC stability; C5 simultaneous bounds
    fams = {fam: ([(f, b) for b in c] if f else c) for fam, (f, c) in FAMILIES.items()}
    for seed in MC_SEEDS:
        pk = subject_picks(ys, seed); pk_sl = SI[pk].reshape(B, -1).astype(np.int32)
        cache = {}
        def deltas(a, b):
            if (a, b) not in cache:
                cache[(a, b)] = f1_batch(y, P[a][1].argmax(1), pk_sl) - f1_batch(y, P[b][1].argmax(1), pk_sl)
            return cache[(a, b)]
        for fam, pairs in fams.items():
            rows = []
            for a, b in pairs:
                d = deltas(a, b); est = f1_macro_fast(y, P[a][1].argmax(1), 3) - f1_macro_fast(y, P[b][1].argmax(1), 3)
                r = {"a": a, "b": b, "delta": float(est), "se": float(d.std(ddof=1)),
                     "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                     "ci90": [float(np.percentile(d, 5)), float(np.percentile(d, 95))], "p": p_two_sided(d)}
                for m in MARGINS:
                    r[f"tost_{m}"] = p_tost(d, m)
                rows.append(r)
            for r, ph in zip(rows, holm([r["p"] for r in rows])):
                r["p_holm"] = ph
            for m in MARGINS:
                for r, ph in zip(rows, holm([r[f"tost_{m}"] for r in rows])):
                    r[f"tost_holm_{m}"] = ph; r[f"equiv_{m}"] = bool(ph < 0.05)
            res["families"].setdefault(fam, {})[seed] = rows
        # simultaneous one-sided 95 % upper bounds for the ablation family (Delta = GH-MoE config - control)
        D = np.stack([deltas(a, b) for a, b in ABL6], 1)
        est = np.array([f1_macro_fast(y, P[a][1].argmax(1), 3) - f1_macro_fast(y, P[b][1].argmax(1), 3) for a, b in ABL6])
        se = D.std(0, ddof=1); T = ((est[None] - D) / se[None]).max(1); c = float(np.percentile(T, 95))
        res["simultaneous"][seed] = {"pairs": [f"{a}-{b}" for a, b in ABL6], "estimate": est.tolist(), "se": se.tolist(),
                                     "pointwise_upper95_onesided": np.percentile(D, 95, 0).tolist(),
                                     "bonferroni_upper95_onesided": np.percentile(D, 100 * (1 - 0.05 / len(ABL6)), 0).tolist(),
                                     "maxT_critical": c, "maxT_upper95_simultaneous": (est + c * se).tolist(),
                                     "maxT_lower95_simultaneous": (est - c * se).tolist()}
        del pk_sl
    # stability summary
    stab = {}
    for fam, by in res["families"].items():
        for i, r0 in enumerate(by[MC_SEEDS[0]]):
            key = f"{r0['a']}-{r0['b']}"
            g = lambda k: [by[sd][i][k] for sd in MC_SEEDS]
            stab[f"{fam}:{key}"] = {"p_holm_range": [min(g("p_holm")), max(g("p_holm"))],
                                    "sig_decisions": sorted(set(v < 0.05 for v in g("p_holm"))),
                                    "tost_holm_0.05_range": [min(g("tost_holm_0.05")), max(g("tost_holm_0.05"))],
                                    "equiv_0.05_decisions": sorted(set(g("equiv_0.05"))),
                                    "tost_holm_0.03_range": [min(g("tost_holm_0.03")), max(g("tost_holm_0.03"))],
                                    "equiv_0.03_decisions": sorted(set(g("equiv_0.03"))),
                                    "ci90_upper_range": [min(v[1] for v in g("ci90")), max(v[1] for v in g("ci90"))]}
    res["stability"] = stab
    res["unstable_decisions"] = [k for k, v in stab.items() if len(v["sig_decisions"]) > 1 or
                                 len(v["equiv_0.05_decisions"]) > 1 or len(v["equiv_0.03_decisions"]) > 1]
    ses = [r["se"] for f in ("hybrid_centred", "convstem_centred") for r in res["families"][f][0]]
    z = stats.norm.ppf
    res["mdd"] = {"method": "retrospective normal approximation: (z_0.975 + z_0.80) x median conditional bootstrap SE",
                  "se_median": float(np.median(ses)), "mdd": float((z(0.975) + z(0.8)) * np.median(ses)),
                  "mdd_holm9_worst": float((z(1 - 0.025 / 9) + z(0.8)) * np.median(ses))}

    # ---- I1
    subj, _, lab = cohort_subjects("t88m", "age60")
    folds = []
    for f in range(5):
        tr, va, te = fold_split(subj, lab, f); folds.append((tr + va, te, lab))
    res["baselines"] = chance_baselines(y, ys, folds)
    res["calibration"] = {}
    for a in archs:
        runs = [R[a][f] for f in range(5)]
        yT = np.concatenate([r["y"] for r in runs]); pR = np.concatenate([r["p"] for r in runs])
        pT = np.concatenate([softmax(np.log(np.clip(r["p"], 1e-8, 1)) / temperature(r["yv"], r["pv"])) for r in runs])
        sT = np.concatenate([r["subj"] for r in runs])
        Ssub, ysub, psub = subject_agg(yT, pR, sT); _, _, psubT = subject_agg(yT, pT, sT)
        res["calibration"][a] = {"classwise_ece": classwise_ece(yT, pR)[0], "classwise_ece_ts": classwise_ece(yT, pT)[0],
                                 "top_label_ece": ece(yT, pR), "top_label_ece_ts": ece(yT, pT),
                                 "brier": brier(yT, pR), "brier_ts": brier(yT, pT),
                                 "subject_brier": brier(ysub, psub), "subject_brier_ts": brier(ysub, psubT),
                                 "subject_top_label_ece": ece(ysub, psub), "subject_top_label_ece_ts": ece(ysub, psubT),
                                 "subject_classwise_ece_ts": classwise_ece(ysub, psubT)[0]}
    fig_calibration(R)

    # ---- D3 age / sex
    age = demo.loc[S, "Age"].values.astype(float); fem = (demo.loc[S, "M/F"] == "F").values.astype(float)
    smd = lambda x, a_, b_: float((x[ys == a_].mean() - x[ys == b_].mean()) /
                                  np.sqrt((x[ys == a_].var(ddof=1) + x[ys == b_].var(ddof=1)) / 2))
    res["balance"] = {"age_smd": {f"{CLASSES[a_]} vs {CLASSES[b_]}": smd(age, a_, b_) for a_, b_ in ((1, 0), (2, 0), (2, 1))},
                      "female_smd": {f"{CLASSES[a_]} vs {CLASSES[b_]}": smd(fem, a_, b_) for a_, b_ in ((1, 0), (2, 0), (2, 1))},
                      "age_quartiles": {CLASSES[c]: np.percentile(age[ys == c], [0, 25, 50, 75, 100]).tolist() for c in range(3)},
                      "female_frac": [float(fem[ys == c].mean()) for c in range(3)]}
    res["sex_stratified"] = {}
    for a in ("hybrid", "swin", "resnet", "swin_dense", "ghmoe_conv", "efficientnet"):
        _, ps_ = subject_agg(*P[a])[1:]; res["sex_stratified"][a] = {}
        for nm, m in (("female", fem == 1), ("male", fem == 0)):
            yy, pp = ys[m], ps_[m]; rng = np.random.default_rng(0); idx = [np.where(yy == c)[0] for c in range(3)]
            ba, au = [], []
            for _ in range(2000):
                k = np.concatenate([rng.choice(ix, len(ix)) for ix in idx])
                ba.append(balanced_accuracy_score(yy[k], pp[k].argmax(1))); au.append(roc_auc_score(yy[k] > 0, 1 - pp[k, 0]))
            res["sex_stratified"][a][nm] = {"n": int(m.sum()), "n_per_class": np.bincount(yy, minlength=3).tolist(),
                                            "balanced_accuracy": float(balanced_accuracy_score(yy, pp.argmax(1))),
                                            "ba_ci95": [float(np.percentile(ba, 2.5)), float(np.percentile(ba, 97.5))],
                                            "auc_cdr0_vs_rest": float(roc_auc_score(yy > 0, 1 - pp[:, 0])),
                                            "auc_ci95": [float(np.percentile(au, 2.5)), float(np.percentile(au, 97.5))]}
    fig_age_dist(age, fem, ys)

    # ---- D4 cohort flow
    d = pd.read_excel(os.path.join(HERE, "data", "meta", "oasis_cross-sectional.xlsx"))
    m1 = d[d["ID"].str.endswith("_MR1")]
    res["cohort_flow"] = {"rows_in_file": int(len(d)), "reliability_MR2_sessions_excluded": int(d["ID"].str.contains("_MR2").sum()),
                          "participants": int(len(m1)), "no_cdr": int(m1["CDR"].isna().sum()),
                          "no_cdr_max_age": float(m1.loc[m1["CDR"].isna(), "Age"].max()),
                          "with_cdr": int(m1["CDR"].notna().sum()),
                          "with_cdr_age_lt60": int(((m1["Age"] < 60) & m1["CDR"].notna()).sum()),
                          "with_cdr_age_lt60_cdr_values": {str(k): int(v) for k, v in m1.loc[(m1["Age"] < 60) & m1["CDR"].notna(), "CDR"].value_counts().items()},
                          "age_ge60": int((m1["Age"] >= 60).sum()),
                          "age_ge60_without_cdr": int(((m1["Age"] >= 60) & m1["CDR"].isna()).sum()),
                          "primary_cohort_cdr": {str(k): int(v) for k, v in m1.loc[m1["Age"] >= 60, "CDR"].value_counts().items()},
                          "primary_mmse_missing": int(m1.loc[m1["Age"] >= 60, "MMSE"].isna().sum()),
                          "per_fold": []}
    for f in range(5):
        tr, va, te = fold_split(subj, lab, f)
        res["cohort_flow"]["per_fold"].append({k: np.bincount([lab[x] for x in v], minlength=3).tolist()
                                               for k, v in (("train", tr), ("val", va), ("test", te))})
    json.dump(res, open(os.path.join(OUT, "stats.json"), "w"), indent=1, default=float)
    report(res)


def fig_calibration(R):
    archs = ["hybrid", "swin", "resnet", "ghmoe_conv"]
    fig, ax = plt.subplots(2, 4, figsize=(15, 7.4))
    for i, a in enumerate(archs):
        runs = [R[a][f] for f in range(5)]
        y = np.concatenate([r["y"] for r in runs]); pR = np.concatenate([r["p"] for r in runs])
        pT = np.concatenate([softmax(np.log(np.clip(r["p"], 1e-8, 1)) / temperature(r["yv"], r["pv"])) for r in runs])
        sT = np.concatenate([r["subj"] for r in runs])
        for row, (lvl, yy, P0, P1) in enumerate((("slice", y, pR, pT),
                                                 ("subject", subject_agg(y, pR, sT)[1], subject_agg(y, pR, sT)[2], subject_agg(y, pT, sT)[2]))):
            a_ = ax[row, i]; a_.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
            for P_, col, nm in ((P0, "#c0392b", "before TS"), (P1, "#1f4e79", "after TS")):
                conf = P_.max(1); hit = P_.argmax(1) == yy; e = np.linspace(0, 1, 11); mid, acc, n = [], [], []
                for lo, hi in zip(e[:-1], e[1:]):
                    m = (conf > lo) & (conf <= hi)
                    if m.sum() >= (20 if lvl == "slice" else 5):
                        mid.append(conf[m].mean()); acc.append(hit[m].mean()); n.append(int(m.sum()))
                a_.plot(mid, acc, "o-", color=col, ms=4, lw=1.6, label=f"{nm} (ECE {ece(yy, P_):.3f})")
                for xm, ya, nn in zip(mid, acc, n):
                    a_.annotate(str(nn), (xm, ya), fontsize=8, color=col, xytext=(3, -10 if col == "#1f4e79" else 4),
                                textcoords="offset points")
            a_.set_title(f"{SHORT[a]} — {lvl} level", fontsize=12); a_.set_xlim(0.2, 1); a_.set_ylim(0, 1)
            a_.set_xlabel("top-label confidence", fontsize=11); a_.grid(alpha=0.3); a_.legend(fontsize=9, loc="upper left")
            a_.tick_params(labelsize=10)
        ax[0, 0].set_ylabel("observed accuracy", fontsize=11); ax[1, 0].set_ylabel("observed accuracy", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FD, "r5_calibration.png"), dpi=200); plt.close(fig)


def fig_age_dist(age, fem, ys):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    cols = ["#2e86c1", "#e67e22", "#c0392b"]
    for c in range(3):
        ax[0].hist(age[ys == c], bins=np.arange(60, 100, 3), alpha=0.45, color=cols[c], label=f"{CLASSES[c]} (n={int((ys == c).sum())})")
    ax[0].set_xlabel("age (years)", fontsize=11); ax[0].set_ylabel("subjects", fontsize=11); ax[0].legend(fontsize=9)
    ax[0].set_title("Age distribution by CDR class (age-restricted cohort)", fontsize=11)
    ax[1].boxplot([age[(ys == c) & (fem == f)] for c in range(3) for f in (1, 0)],
                  labels=[f"{CLASSES[c]}\n{'F' if f else 'M'}" for c in range(3) for f in (1, 0)])
    ax[1].set_ylabel("age (years)", fontsize=11); ax[1].set_title("Age by class and sex", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FD, "r5_age_distribution.png"), dpi=200); plt.close(fig)


def report(r):
    print("baselines", json.dumps(r["baselines"], indent=0))
    for a, M in r["subject"].items():
        print(f"{SHORT[a]:>12s} subjF1 {M['f1_macro']:.3f} {np.round(M['ci95']['f1_macro'], 3)} BA {M['balanced_accuracy']:.3f} "
              f"AUC01 {M['auc_cdr0_vs_rest']:.3f} {np.round(M['ci95']['auc_cdr0_vs_rest'], 3)} OvR {np.round(M['auc_ovr'], 3)} "
              f"sens {np.round(M['sensitivity'], 2)}")
    print("simultaneous seed0", json.dumps(r["simultaneous"][0], indent=0))
    print("unstable", r["unstable_decisions"]); print("mdd", r["mdd"])
    print("balance", r["balance"]); print("flow", {k: v for k, v in r["cohort_flow"].items() if k != "per_fold"})


if __name__ == "__main__":
    main()
