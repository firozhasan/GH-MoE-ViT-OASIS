# -*- coding: utf-8 -*-
"""Third-round analyses on the existing primary cross-validation predictions (no retraining).
  1. equivalence: two one-sided tests (TOST) via the paired subject-cluster bootstrap, margins +-0.03 and +-0.05
     macro F1 (equivalent at margin d iff the 90 % bootstrap interval lies inside (-d, d)); Holm within family;
     minimum detectable difference (80 % power, two-sided alpha 0.05, and with the Holm worst case) from the
     bootstrap SE of each paired difference
  2. age-adjusted disease discrimination (subject level, CDR 0 vs. > 0): logistic regression on age + sex with
     and without each model's out-of-fold score (likelihood-ratio test, AUC gain), and score AUC within age strata
  3. cohort balance: Kruskal-Wallis test of age across classes, direct (non-cross-validated) Mann-Whitney AUC of
     age and of sex for CDR 0 vs. > 0, chi-square test of sex x class
  4. within-model validation-test association (fold scores centred on each model's mean)
Output: results_cv/r3.json"""
import os, sys, json
import numpy as np
from scipy import stats
from scipy.special import logit
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(__file__))
from analyze_cv import load, pooled, Boot, FAMILIES, MAIN, ABL, REG, subject_agg
from analyze_subject import f1_macro_fast, holm
from data_cv import demographics

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARGINS = (0.03, 0.05)
STRATA = ((60, 69), (70, 79), (80, 120))


def boot_deltas(bt, ya, yb):
    return np.array([f1_macro_fast(bt.y[k], ya[k], 3) - f1_macro_fast(bt.y[k], yb[k], 3) for k in bt.picks])


def equivalence(R):
    P = {a: pooled(R[a]) for a in R}
    a0 = next(iter(P)); y, _, s = P[a0]
    bt = Boot(y, s, seed=0)                                     # the same replicates as the main analysis
    out = {}
    for fam, (focal, comps) in FAMILIES.items():
        pairs = [(focal, b) for b in comps] if focal else comps
        res = []
        for a, b in pairs:
            d = boot_deltas(bt, P[a][1].argmax(1), P[b][1].argmax(1))
            est = f1_macro_fast(y, P[a][1].argmax(1), 3) - f1_macro_fast(y, P[b][1].argmax(1), 3)
            se = float(d.std(ddof=1))
            r = {"a": a, "b": b, "delta": float(est), "ci90": [float(np.percentile(d, 5)), float(np.percentile(d, 95))],
                 "se": se}
            for m in MARGINS:
                r[f"tost_p_{m}"] = float(max((d <= -m).mean(), (d >= m).mean(), 1.0 / len(d)))
            res.append(r)
        for m in MARGINS:
            for r, ph in zip(res, holm([r[f"tost_p_{m}"] for r in res])):
                r[f"tost_p_holm_{m}"] = ph
                r[f"equivalent_{m}"] = bool(ph < 0.05)
        out[fam] = res
    ses = [r["se"] for f in ("hybrid_centred", "convstem_centred") for r in out[f]]
    z80 = stats.norm.ppf(0.80)
    out["mdd"] = {"se_median": float(np.median(ses)), "se_range": [float(min(ses)), float(max(ses))],
                  "mdd_unadjusted": float((stats.norm.ppf(0.975) + z80) * np.median(ses)),
                  "mdd_holm9_worst": float((stats.norm.ppf(1 - 0.025 / 9) + z80) * np.median(ses))}
    return out, P


def age_adjusted(P):
    demo = demographics(); out = {}
    for a in MAIN + ABL + REG:
        y, p, s = P[a]; S, ys, ps = subject_agg(y, p, s)
        yb = (ys > 0).astype(int); score = 1 - ps[:, 0]
        age = demo.loc[S, "Age"].values.astype(float); fem = (demo.loc[S, "M/F"] == "F").values.astype(float)
        X0 = sm.add_constant(np.column_stack([(age - 75) / 10, fem]))
        X1 = sm.add_constant(np.column_stack([(age - 75) / 10, fem, logit(np.clip(score, 1e-4, 1 - 1e-4))]))
        m0 = sm.Logit(yb, X0).fit(disp=0); m1 = sm.Logit(yb, X1).fit(disp=0)
        lr = 2 * (m1.llf - m0.llf)
        r = {"auc_age_sex": float(roc_auc_score(yb, m0.predict(X0))), "auc_age_sex_score": float(roc_auc_score(yb, m1.predict(X1))),
             "auc_score_alone": float(roc_auc_score(yb, score)), "lr_chi2": float(lr), "lr_p": float(stats.chi2.sf(lr, 1)),
             "score_or_per_logit": float(np.exp(m1.params[-1])), "strata": {}}
        rng = np.random.default_rng(0)
        for lo, hi in STRATA:
            m = (age >= lo) & (age <= hi)
            if m.sum() > 5 and 0 < yb[m].sum() < m.sum():
                bs = []
                idx = np.where(m)[0]
                for _ in range(2000):
                    k = rng.choice(idx, len(idx))
                    if 0 < yb[k].sum() < len(k):
                        bs.append(roc_auc_score(yb[k], score[k]))
                r["strata"][f"{lo}-{hi if hi < 120 else ''}"] = {
                    "n": int(m.sum()), "n_cdr_pos": int(yb[m].sum()), "auc": float(roc_auc_score(yb[m], score[m])),
                    "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        out[a] = r
    return out


def cohort_balance(P):
    demo = demographics(); y, _, s = P["hybrid"]; S, ys, _ = subject_agg(y, np.zeros((len(y), 3)), s)
    age = demo.loc[S, "Age"].values.astype(float); fem = (demo.loc[S, "M/F"] == "F").values
    kw = stats.kruskal(*[age[ys == k] for k in range(3)])
    tab = np.array([[np.sum((ys == k) & fem), np.sum((ys == k) & ~fem)] for k in range(3)])
    chi = stats.chi2_contingency(tab)
    yb = ys > 0
    return {"kruskal_age": {"H": float(kw.statistic), "p": float(kw.pvalue)},
            "age_auc_direct": float(roc_auc_score(yb, age)),
            "age_mannwhitney_p": float(stats.mannwhitneyu(age[yb], age[~yb]).pvalue),
            "sex_by_class": tab.tolist(), "sex_chi2": {"chi2": float(chi[0]), "p": float(chi[1]), "dof": int(chi[2])},
            "sex_auc_direct": float(roc_auc_score(yb, fem.astype(float))),
            "female_frac": [float(fem[ys == k].mean()) for k in range(3)]}


def val_test_within(R):
    xs, ys_, per = [], [], []
    for a, runs in R.items():
        v = np.array([runs[f]["best_val_f1"] for f in range(5)])
        t = np.array([f1_macro_fast(runs[f]["y"], runs[f]["p"].argmax(1), 3) for f in range(5)])
        xs += list(v - v.mean()); ys_ += list(t - t.mean()); per.append(stats.spearmanr(v, t)[0])
    r, p = stats.spearmanr(xs, ys_)
    return {"centred_spearman": float(r), "p": float(p), "n": len(xs),
            "per_model_spearman_mean": float(np.nanmean(per)), "per_model_spearman_median": float(np.nanmedian(per)),
            "n_models": len(per)}


def main():
    R = load("t88m_age60")
    eq, P = equivalence(R)
    out = {"margins": MARGINS, "equivalence": eq, "age_adjusted": age_adjusted(P), "balance": cohort_balance(P),
           "val_test_within": val_test_within(R)}
    json.dump(out, open(os.path.join(HERE, "results_cv", "r3.json"), "w"), indent=2)
    print(json.dumps(out["equivalence"]["mdd"], indent=1))
    for fam in ("hybrid_centred", "convstem_centred", "mechanism", "regularisation"):
        print("\n", fam)
        for r in eq[fam]:
            print(f"  {r['a']:>11s}-{r['b']:<16s} d={r['delta']:+.3f} 90%CI [{r['ci90'][0]:+.3f},{r['ci90'][1]:+.3f}] "
                  f"eq.03 p={r['tost_p_holm_0.03']:.3f} {r['equivalent_0.03']}  eq.05 p={r['tost_p_holm_0.05']:.3f} {r['equivalent_0.05']}")
    for a in MAIN:
        r = out["age_adjusted"][a]
        print(a, f"AUC age+sex {r['auc_age_sex']:.3f} -> +score {r['auc_age_sex_score']:.3f}  LR p={r['lr_p']:.2g}  strata",
              {k: (v["n"], round(v["auc"], 2)) for k, v in r["strata"].items()})
    print(out["balance"]); print(out["val_test_within"])


if __name__ == "__main__":
    main()
