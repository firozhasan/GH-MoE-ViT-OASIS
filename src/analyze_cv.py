# -*- coding: utf-8 -*-
"""Aggregate the second-revision cross-validation runs (results_cv/<exp>/) into
  results_cv/summary_cv.json   every number quoted in the manuscript
  results_cv/summary_cv.md     human-readable tables
  figures/cv_*.png             figures
Point estimates are computed on the pooled out-of-fold (OOF) predictions: every subject of the cohort is tested
exactly once, by the model of the fold that held it out. Uncertainty: subject-cluster bootstrap (subjects resampled
with replacement within class; all slices of a drawn subject are kept), paired across models because all models
see the same subjects. Fold-wise mean +- SD is reported alongside. Holm correction is applied within each
pre-declared comparison family (FAMILIES)."""
import os, sys, json, glob
import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from data_cv import demographics, CLASSES
from analyze_subject import f1_macro_fast, holm, msd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RD = os.path.join(HERE, "results_cv"); FD = os.path.join(HERE, "figures")
B_BOOT = 2000
MAIN = ["hybrid", "vit", "swin", "maxvit", "resnet", "efficientnet", "densenet", "simplecnn", "ghmoe", "ghmoe_conv"]
ABL = ["swin_dense", "hybrid_nogate", "hybrid_dense", "hybrid_nofusion", "hybrid_nomonitor", "vit_tiny_conv"]
REG = ["swin_reg", "hybrid_reg"]
LABEL = {"hybrid": "Hybrid (Swin-T + GH-MoE)", "vit": "ViT-Small/16", "swin": "Swin-Tiny", "maxvit": "MaxViT-Tiny",
         "resnet": "ResNet-50", "efficientnet": "EfficientNet-B0", "densenet": "DenseNet-121",
         "simplecnn": "Simple CNN (scratch)", "ghmoe": "GH-MoE ViT (scratch)",
         "ghmoe_conv": "GH-MoE ViT + conv stem (scratch)",
         "swin_dense": "Swin-T stages 1–3 + 2 dense blocks", "hybrid_nogate": "Hybrid, no gate (g = 1)",
         "hybrid_dense": "Hybrid, dense SwiGLU FFN (no MoE)", "hybrid_nofusion": "Hybrid, no local–global fusion",
         "hybrid_nomonitor": "Hybrid, no monitor token", "vit_tiny_conv": "ViT-Tiny + conv stem (scratch)",
         "swin_reg": "Swin-Tiny, regularised", "hybrid_reg": "Hybrid, regularised"}
SHORT = {"hybrid": "Hybrid", "vit": "ViT-S", "swin": "Swin-T", "maxvit": "MaxViT-T", "resnet": "ResNet-50",
         "efficientnet": "EffNet-B0", "densenet": "DenseNet-121", "simplecnn": "SimpleCNN", "ghmoe": "GH-MoE",
         "ghmoe_conv": "GH-MoE+conv", "swin_dense": "Swin-T+dense", "hybrid_nogate": "−gate",
         "hybrid_dense": "−MoE", "hybrid_nofusion": "−fusion", "hybrid_nomonitor": "−monitor",
         "vit_tiny_conv": "ViT-Ti+conv", "swin_reg": "Swin-T reg.", "hybrid_reg": "Hybrid reg."}
FAMILIES = {   # name -> (focal model, comparators); Holm within each family
    "hybrid_centred": ("hybrid", [a for a in MAIN if a != "hybrid"]),
    "convstem_centred": ("ghmoe_conv", [a for a in MAIN if a != "ghmoe_conv"]),
    "mechanism": (None, [("hybrid", "swin_dense"), ("hybrid", "hybrid_nogate"), ("hybrid", "hybrid_dense"),
                         ("hybrid", "hybrid_nofusion"), ("hybrid", "hybrid_nomonitor"),
                         ("ghmoe_conv", "vit_tiny_conv"), ("ghmoe_conv", "ghmoe")]),
    "regularisation": (None, [("swin_reg", "swin"), ("hybrid_reg", "hybrid")]),
}


# ------------------------------------------------------------------ loading
def load(exp):
    R = {}
    for f in glob.glob(os.path.join(RD, exp, "*_results.json")):
        d = json.load(open(f))
        if d.get("repeat", 0):
            continue
        z = np.load(f.replace("_results.json", "_preds.npz"))
        d.update({k: z[k] for k in z.files})
        R.setdefault(d["arch"], {})[d["fold"]] = d
    return {a: v for a, v in R.items() if len(v) == 5}


def pooled(runs):
    y = np.concatenate([runs[f]["y"] for f in range(5)]); p = np.concatenate([runs[f]["p"] for f in range(5)])
    s = np.concatenate([runs[f]["subj"] for f in range(5)])
    o = np.lexsort((np.arange(len(s)), s))            # canonical order (subject, slice) for pairing across models
    return y[o], p[o], s[o]


# ------------------------------------------------------------------ metrics
def ece(y, p, n_bins=15):
    conf = p.max(1); acc = (p.argmax(1) == y).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1); e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def brier(y, p):
    return float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean())


def temperature(yv, pv):
    lv = np.log(np.clip(pv, 1e-8, 1))
    nll = lambda T: -np.mean(np.log(np.clip(softmax(lv / T)[np.arange(len(yv)), yv], 1e-12, 1)))
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def subject_agg(y, p, s):
    S = np.unique(s); ys = np.array([y[s == u][0] for u in S]); ps = np.stack([p[s == u].mean(0) for u in S])
    return S, ys, ps


def metrics(y, p, s):
    yp = p.argmax(1)
    out = {"f1_macro": float(f1_score(y, yp, average="macro")), "accuracy": float((yp == y).mean()),
           "balanced_accuracy": float(balanced_accuracy_score(y, yp)),
           "roc_auc_macro": float(roc_auc_score(np.eye(3)[y], p, average="macro", multi_class="ovr")),
           "ece": ece(y, p), "brier": brier(y, p)}
    S, ys, ps = subject_agg(y, p, s)
    out.update({"subject_f1_macro": float(f1_score(ys, ps.argmax(1), average="macro")),
                "subject_bal_accuracy": float(balanced_accuracy_score(ys, ps.argmax(1))),
                "subject_auc_macro": float(roc_auc_score(np.eye(3)[ys], ps, average="macro", multi_class="ovr")),
                "subject_auc_cdr0_vs_rest": float(roc_auc_score(ys > 0, 1 - ps[:, 0]))})
    pc = {}
    for k, c in enumerate(CLASSES):
        tp = ((yp == k) & (y == k)).sum(); fp = ((yp == k) & (y != k)).sum(); fn = ((yp != k) & (y == k)).sum()
        pc[c] = {"precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
                 "f1": float(2 * tp / max(2 * tp + fp + fn, 1)), "roc_auc": float(roc_auc_score(y == k, p[:, k])),
                 "n_subjects": int(sum(ys == k))}
    out["per_class"] = pc
    cm = np.bincount(y * 3 + yp, minlength=9).reshape(3, 3); out["confusion"] = cm.tolist()
    return out


class Boot:
    """subject-cluster bootstrap on pooled OOF predictions (indices shared across models)."""
    def __init__(self, y, s, seed=0):
        self.y = y; subs = np.unique(s); idx = {u: np.where(s == u)[0] for u in subs}
        by = {}
        for u in subs:
            by.setdefault(int(y[idx[u][0]]), []).append(u)
        rng = np.random.default_rng(seed)
        self.picks = [np.concatenate([idx[u] for c, us in sorted(by.items()) for u in rng.choice(us, len(us))])
                      for _ in range(B_BOOT)]

    def ci(self, yp):
        v = np.array([f1_macro_fast(self.y[k], yp[k], 3) for k in self.picks])
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    def delta(self, ya, yb):
        d = np.array([f1_macro_fast(self.y[k], ya[k], 3) - f1_macro_fast(self.y[k], yb[k], 3) for k in self.picks])
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        return {"delta": float(f1_macro_fast(self.y, ya, 3) - f1_macro_fast(self.y, yb, 3)),
                "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                "p": float(max(p, 1.0 / B_BOOT))}


# ------------------------------------------------------------------ per experiment
def summarise(exp, R, seed=0):
    archs = [a for a in MAIN + ABL + REG if a in R]
    if not archs:
        return None
    demo = demographics()
    P = {a: pooled(R[a]) for a in archs}
    y0, _, s0 = P[archs[0]]
    for a in archs:
        assert np.array_equal(P[a][0], y0) and np.array_equal(P[a][2], s0), f"{exp}: {a} has a different test pool"
    bt = Boot(y0, s0, seed)
    out = {"n_subjects": int(len(np.unique(s0))), "n_slices": int(len(y0)),
           "subjects_per_class": {c: int(len(np.unique(s0[y0 == k]))) for k, c in enumerate(CLASSES)}, "models": {}}
    for a in archs:
        y, p, s = P[a]; runs = [R[a][f] for f in range(5)]
        M = metrics(y, p, s); M["f1_ci95"] = bt.ci(p.argmax(1))
        fold = {k: msd([metrics(r["y"], r["p"], r["subj"])[k] for r in runs])
                for k in ("f1_macro", "roc_auc_macro", "subject_bal_accuracy")}
        # temperature scaling fitted on each fold's validation predictions, applied to its test predictions
        pts = []
        for r in runs:
            T = temperature(r["yv"], r["pv"]); pts.append((T, softmax(np.log(np.clip(r["p"], 1e-8, 1)) / T)))
        yT = np.concatenate([r["y"] for r in runs]); pT = np.concatenate([q for _, q in pts])
        M.update({"fold": fold, "params_M": runs[0]["n_params_M"], "label": LABEL[a],
                  "best_epoch": [r["best_epoch"] for r in runs], "epochs_run": [r["epochs_run"] for r in runs],
                  "best_val_f1": [r["best_val_f1"] for r in runs],
                  "test_f1_per_fold": [metrics(r["y"], r["p"], r["subj"])["f1_macro"] for r in runs],
                  "train_min": float(np.mean([r["train_sec"] for r in runs]) / 60),
                  "temperature": [T for T, _ in pts], "ece_ts": ece(yT, pT), "brier_ts": brier(yT, pT)})
        # residual age signal among CDR-0 test subjects: Spearman(age, P(CDR > 0))
        S, ys, ps = subject_agg(y, p, s); m0 = ys == 0
        ages = demo.loc[S[m0], "Age"].values.astype(float)
        rho, pr = stats.spearmanr(ages, 1 - ps[m0, 0])
        M["cdr0_age_vs_pdem"] = {"rho": float(rho), "p": float(pr), "n": int(m0.sum())}
        if exp == "kag_all":                          # same models scored only on their test subjects aged >= 60
            old = np.isin(s, [u for u in S if demo.loc[u, "Age"] >= 60 and not np.isnan(demo.loc[u, "CDR"])])
            M["restricted_age60"] = {k: v for k, v in metrics(y[old], p[old], s[old]).items()
                                     if k in ("f1_macro", "roc_auc_macro", "subject_bal_accuracy",
                                              "subject_auc_cdr0_vs_rest")}
            M["pdem_cdr0_lt60_vs_ge60"] = [float((1 - ps[m0 & (np.array([demo.loc[u, 'Age'] for u in S]) < 60), 0]).mean()),
                                           float((1 - ps[m0 & (np.array([demo.loc[u, 'Age'] for u in S]) >= 60), 0]).mean())]
        if R[a][0].get("routing_test_per_class") is not None:
            M["routing_per_class"] = np.mean([np.array(r["routing_test_per_class"]) for r in runs], 0).tolist()
        out["models"][a] = M
    # comparison families
    out["families"] = {}
    for fam, (focal, comps) in FAMILIES.items():
        pairs = [(focal, b) for b in comps] if focal else comps
        pairs = [(a, b) for a, b in pairs if a in P and b in P]
        if not pairs:
            continue
        res = []
        for a, b in pairs:
            d = bt.delta(P[a][1].argmax(1), P[b][1].argmax(1))
            fa = out["models"][a]["test_f1_per_fold"]; fb = out["models"][b]["test_f1_per_fold"]
            d["paired_t_folds_p"] = float(stats.ttest_rel(fa, fb).pvalue)
            d.update({"a": a, "b": b}); res.append(d)
        for d, ph in zip(res, holm([d["p"] for d in res])):
            d["p_holm"] = ph
        out["families"][fam] = res
    # early-stopping noise: does the selected validation score predict the test score?
    bv = sum([out["models"][a]["best_val_f1"] for a in archs], []); tf = sum([out["models"][a]["test_f1_per_fold"] for a in archs], [])
    rho, pr = stats.spearmanr(bv, tf)
    out["val_test_spearman"] = {"rho": float(rho), "p": float(pr), "n_runs": len(bv)}
    out["_P"] = P
    return out


def paired_across_exps(A, B, archs, seed=1):
    """same subjects, two input variants (e.g. skull-stripped vs not): bootstrap of F1(A) - F1(B) per model."""
    res = {}
    for a in archs:
        if a in A["_P"] and a in B["_P"]:
            ya, pa, sa = A["_P"][a]; yb, pb, sb = B["_P"][a]
            assert np.array_equal(sa, sb)
            res[a] = Boot(ya, sa, seed).delta(pa.argmax(1), pb.argmax(1))
    for d, ph in zip(res.values(), holm([d["p"] for d in res.values()])):
        d["p_holm"] = ph
    return res


# ------------------------------------------------------------------ figures
COL = {"hybrid": "#c0392b", "vit": "#2e86c1", "swin": "#5dade2", "maxvit": "#85c1e9", "resnet": "#7f8c8d",
       "efficientnet": "#a6a64b", "densenet": "#17a589", "simplecnn": "#8e5b3c", "ghmoe": "#d4ac0d",
       "ghmoe_conv": "#e67e22", "swin_dense": "#5b2c6f", "hybrid_nogate": "#e6b0aa", "hybrid_dense": "#d98880",
       "hybrid_nofusion": "#cd6155", "hybrid_nomonitor": "#922b21", "vit_tiny_conv": "#f8c471",
       "swin_reg": "#1b4f72", "hybrid_reg": "#641e16"}


def fig_main(S):
    archs = [a for a in MAIN if a in S["models"]]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2)); x = np.arange(len(archs))
    for i, (k, t) in enumerate((("f1_macro", "Macro F1 (slice, pooled OOF)"), ("roc_auc_macro", "Macro ROC-AUC (slice)"),
                                ("subject_bal_accuracy", "Balanced accuracy (subject)"))):
        v = [S["models"][a][k] for a in archs]
        ax[i].bar(x, v, color=[COL[a] for a in archs], edgecolor="black", lw=0.4)
        if k == "f1_macro":
            lo = [v[j] - S["models"][a]["f1_ci95"][0] for j, a in enumerate(archs)]
            hi = [S["models"][a]["f1_ci95"][1] - v[j] for j, a in enumerate(archs)]
            ax[i].errorbar(x, v, yerr=[lo, hi], fmt="none", ecolor="black", capsize=3)
        for j, a in enumerate(archs):
            fv = S["models"][a]["fold"][k]["values"]
            ax[i].scatter([j] * len(fv), fv, s=8, color="black", zorder=3)
        ax[i].axhline(1 / 3 if k != "roc_auc_macro" else 0.5, color="grey", ls="--", lw=0.8)
        ax[i].set_xticks(x); ax[i].set_xticklabels([SHORT[a] for a in archs], rotation=55, ha="right")
        ax[i].set_title(t, fontsize=9); ax[i].set_ylim(0, 1); ax[i].grid(axis="y", alpha=0.3)
    fig.suptitle("Primary analysis: skull-stripped T88 slices, age ≥ 60, three classes, subject-level 5-fold CV "
                 "(bars: pooled OOF; dots: folds; error bars: subject bootstrap 95% CI)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FD, "cv_fig_main.png"), dpi=200); plt.close(fig)


def fig_forest(S):
    rows = []
    for fam, title in (("mechanism", "mechanism ablations"), ("convstem_centred", "conv-stem GH-MoE vs. others"),
                       ("hybrid_centred", "Hybrid vs. others")):
        for d in S["families"].get(fam, []):
            rows.append((f"{SHORT[d['a']]} − {SHORT[d['b']]}", d, title))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(rows) + 1.2))
    for i, (lab, d, t) in enumerate(rows[::-1]):
        ax.errorbar(d["delta"], i, xerr=[[d["delta"] - d["ci95"][0]], [d["ci95"][1] - d["delta"]]], fmt="o",
                    color="#c0392b" if d["p_holm"] < 0.05 else "black", ms=4, capsize=2)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{r[0]}  [{r[2]}]" for r in rows[::-1]], fontsize=7)
    ax.set_xlabel("Δ macro F1 (pooled OOF), subject-bootstrap 95% CI; red = Holm p < 0.05")
    fig.tight_layout(); fig.savefig(os.path.join(FD, "cv_fig_forest.png"), dpi=200); plt.close(fig)


def fig_age(K):
    """community data, all ages: P(CDR > 0) vs age for CDR-0 test subjects."""
    if K is None:
        return
    demo = demographics(); archs = [a for a in ("swin", "resnet", "hybrid", "ghmoe_conv") if a in K["_P"]]
    fig, ax = plt.subplots(1, len(archs), figsize=(3.3 * len(archs), 3.2), sharey=True)
    for i, a in enumerate(archs):
        y, p, s = K["_P"][a]; S, ys, ps = subject_agg(y, p, s)
        age = np.array([demo.loc[u, "Age"] for u in S]); cdr = np.array([demo.loc[u, "CDR"] for u in S])
        for k, (c, mk) in enumerate((("#2e86c1", "o"), ("#e67e22", "^"), ("#c0392b", "s"))):
            m = ys == k
            ax[i].scatter(age[m], 1 - ps[m, 0], s=9, c=c, marker=mk, label=CLASSES[k], alpha=0.75,
                          edgecolors="none")
        ax[i].scatter(age[(ys == 0) & np.isnan(cdr)], 1 - ps[(ys == 0) & np.isnan(cdr), 0], s=14, facecolors="none",
                      edgecolors="black", lw=0.5, label="no CDR (labelled CDR0)")
        r = K["models"][a]["cdr0_age_vs_pdem"]
        ax[i].set_title(f"{SHORT[a]}  (CDR0: ρ = {r['rho']:.2f})", fontsize=9); ax[i].set_xlabel("age (years)")
        ax[i].axvline(60, color="grey", ls=":", lw=0.8); ax[i].grid(alpha=0.3)
    ax[0].set_ylabel("predicted P(CDR > 0), subject mean"); ax[0].legend(fontsize=6, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(FD, "cv_fig_age.png"), dpi=200); plt.close(fig)


def fig_calibration(S):
    archs = [a for a in ("hybrid", "ghmoe_conv", "swin", "resnet") if a in S["_P"]]
    fig, ax = plt.subplots(1, len(archs), figsize=(3.2 * len(archs), 3.2), sharey=True)
    for i, a in enumerate(archs):
        y, p, _ = S["_P"][a]; conf = p.max(1); acc = (p.argmax(1) == y)
        e = np.linspace(0, 1, 11); mid, av, n = [], [], []
        for lo, hi in zip(e[:-1], e[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() > 20:
                mid.append(conf[m].mean()); av.append(acc[m].mean()); n.append(m.sum())
        ax[i].plot([0, 1], [0, 1], color="grey", ls="--", lw=0.8); ax[i].plot(mid, av, "o-", color=COL[a], ms=3)
        M = S["models"][a]
        ax[i].set_title(f"{SHORT[a]}: ECE {M['ece']:.3f} → {M['ece_ts']:.3f} (TS)", fontsize=8.5)
        ax[i].set_xlabel("confidence"); ax[i].grid(alpha=0.3)
    ax[0].set_ylabel("accuracy")
    fig.tight_layout(); fig.savefig(os.path.join(FD, "cv_fig_calibration.png"), dpi=200); plt.close(fig)


# ------------------------------------------------------------------ main
def strip(o):
    return {k: v for k, v in o.items() if k != "_P"} if o else None


def main():
    os.makedirs(FD, exist_ok=True)
    E = {e: summarise(e, load(e)) for e in ("t88m_age60", "t88u_age60", "kag_all", "kag_age60")}
    out = {e: strip(v) for e, v in E.items()}
    if E["t88m_age60"] and E["t88u_age60"]:
        out["skullstrip_effect"] = paired_across_exps(E["t88m_age60"], E["t88u_age60"], MAIN)
    age = os.path.join(RD, "age_confound.json")
    out["age_confound"] = json.load(open(age)) if os.path.exists(age) else None
    json.dump(out, open(os.path.join(RD, "summary_cv.json"), "w"), indent=2, default=float)
    if E["t88m_age60"]:
        fig_main(E["t88m_age60"]); fig_forest(E["t88m_age60"]); fig_calibration(E["t88m_age60"])
    fig_age(E["kag_all"])
    write_md(out)
    print("wrote results_cv/summary_cv.json / summary_cv.md / figures/cv_*.png")


def write_md(o):
    L = []
    for e in ("t88m_age60", "t88u_age60", "kag_all", "kag_age60"):
        S = o.get(e)
        if not S:
            continue
        L += [f"\n# {e}  ({S['n_subjects']} subjects {S['subjects_per_class']}, {S['n_slices']} slices)\n",
              "| Model | Params | F1 (OOF) [95% CI] | F1 folds | AUC | Subj bal acc | Subj AUC CDR0-vs-rest | ECE → TS | CDR0 age ρ | best ep |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for a, M in S["models"].items():
            L.append(f"| {M['label']} | {M['params_M']:.1f} | {M['f1_macro']:.3f} [{M['f1_ci95'][0]:.3f}, {M['f1_ci95'][1]:.3f}] | "
                     f"{M['fold']['f1_macro']['mean']:.3f} ± {M['fold']['f1_macro']['sd']:.3f} | {M['roc_auc_macro']:.3f} | "
                     f"{M['subject_bal_accuracy']:.3f} | {M['subject_auc_cdr0_vs_rest']:.3f} | {M['ece']:.3f} → {M['ece_ts']:.3f} | "
                     f"{M['cdr0_age_vs_pdem']['rho']:+.2f} | {M['best_epoch']} |"
                     + (f" restricted≥60 F1 {M['restricted_age60']['f1_macro']:.3f}" if "restricted_age60" in M else ""))
        for fam, res in S["families"].items():
            L += [f"\n## {e}: {fam}\n", "| A − B | ΔF1 | 95% CI | p | p Holm | fold t p |", "|---|---|---|---|---|---|"]
            for d in res:
                L.append(f"| {SHORT[d['a']]} − {SHORT[d['b']]} | {d['delta']:+.3f} | [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] | "
                         f"{d['p']:.4f} | {d['p_holm']:.4f} | {d['paired_t_folds_p']:.3f} |")
        L.append(f"\nval-vs-test Spearman: {S['val_test_spearman']}")
    if o.get("skullstrip_effect"):
        L += ["\n# skull-stripped − unmasked (t88)\n"] + [f"- {a}: {d['delta']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] p={d['p']:.4f} holm={d['p_holm']:.4f}"
                                                         for a, d in o["skullstrip_effect"].items()]
    open(os.path.join(RD, "summary_cv.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
