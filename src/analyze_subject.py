# -*- coding: utf-8 -*-
"""Aggregate the subject-level, multi-seed OASIS runs (results_subject/) into
  - results_subject/summary.json        every number quoted in the revised manuscript
  - results_subject/summary.md          human-readable tables
  - figures/rev_*.png                   revised figures
Statistics: mean +- SD and t-based 95% CI over seeds; Hybrid-vs-baseline paired t-test over
seeds and a subject-cluster bootstrap of the macro-F1 difference (pooled over seeds), with Holm
correction across the baseline comparisons."""
import os, sys, json, glob
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RD = os.path.join(HERE, "results_subject"); FD = os.path.join(HERE, "figures")
ORDER = ["hybrid", "vit", "swin", "maxvit", "resnet", "efficientnet", "densenet", "simplecnn", "ghmoe", "ghmoe_conv"]
LABEL = {"hybrid": "Hybrid (Swin-T + GH-MoE)", "vit": "ViT-Small/16", "swin": "Swin-Tiny", "maxvit": "MaxViT-Tiny",
         "resnet": "ResNet-50", "efficientnet": "EfficientNet-B0", "densenet": "DenseNet-121",
         "simplecnn": "Simple CNN (scratch)", "ghmoe": "GH-MoE ViT (scratch)", "ghmoe_conv": "GH-MoE ViT + conv stem (scratch)"}
SHORT = {"hybrid": "Hybrid", "vit": "ViT-S", "swin": "Swin-T", "maxvit": "MaxViT-T", "resnet": "ResNet-50",
         "efficientnet": "EffNet-B0", "densenet": "DenseNet-121", "simplecnn": "SimpleCNN", "ghmoe": "GH-MoE",
         "ghmoe_conv": "GH-MoE+conv"}
CLS_SHORT = {"MildDemented": "Mild", "ModerateDemented": "Moderate", "NonDemented": "Non", "VeryMildDemented": "Very-mild"}
B_BOOT = 2000


def load():
    R = {}
    for f in glob.glob(os.path.join(RD, "oasis_*_results.json")):
        d = json.load(open(f))
        z = np.load(f.replace("_results.json", "_preds.npz"))
        d["_y"], d["_p"], d["_subj"] = z["y"], z["p"], z["subj"]
        R.setdefault(d["arch"], {})[d["seed"]] = d
    return R


def msd(v):
    v = np.asarray(v, float); n = len(v)
    m = float(v.mean()); s = float(v.std(ddof=1)) if n > 1 else 0.0
    h = float(stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": m, "sd": s, "ci95": [m - h, m + h], "n": n, "values": v.tolist()}


def f1_macro_fast(y, yp, C):
    cm = np.bincount(y * C + yp, minlength=C * C).reshape(C, C)
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    d = 2 * tp + fp + fn
    return float(np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)))


def cluster_bootstrap_delta(A, Bm, seeds, rng):
    """subject-cluster bootstrap of mean_over_seeds( F1(A) - F1(B) ). Resamples test subjects
    with replacement within each class, so the within-subject slice correlation is respected."""
    C = A[seeds[0]]["_p"].shape[1]
    per_seed = []
    for s in seeds:
        y, subj = A[s]["_y"], A[s]["_subj"]
        assert np.array_equal(subj, Bm[s]["_subj"]), "different test sets for the same seed"
        pa, pb = A[s]["_p"].argmax(1), Bm[s]["_p"].argmax(1)
        subs = np.unique(subj); idx = {u: np.where(subj == u)[0] for u in subs}
        by_cls = {}
        for u in subs:
            by_cls.setdefault(int(y[idx[u][0]]), []).append(u)
        deltas = np.empty(B_BOOT)
        for b in range(B_BOOT):
            pick = np.concatenate([idx[u] for c, us in by_cls.items() for u in rng.choice(us, len(us))])
            deltas[b] = f1_macro_fast(y[pick], pa[pick], C) - f1_macro_fast(y[pick], pb[pick], C)
        per_seed.append(deltas)
    d = np.mean(per_seed, 0)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"delta_mean": float(d.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_two_sided": float(max(p, 1.0 / B_BOOT))}


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def main():
    R = load()
    archs = [a for a in ORDER if a in R]
    seeds_common = sorted(set.intersection(*[set(R[a]) for a in archs]))
    classes = R[archs[0]][seeds_common[0]]["classes"]
    S = {"seeds": seeds_common, "classes": classes, "models": {}, "split": {}}

    # ------------------------------------------------ split description
    for s in seeds_common:
        S["split"][s] = R["hybrid"][s]["split"]

    # ------------------------------------------------ per-model summaries
    for a in archs:
        runs = [R[a][s] for s in seeds_common]
        tm = lambda k: [r["test_metrics"][k] for r in runs]
        M = {"label": LABEL[a], "params_M": runs[0]["n_params_M"], "family": runs[0]["family"],
             "recipe": runs[0]["recipe"], "batch": runs[0]["batch"],
             "epochs_run": [r["epochs_run"] for r in runs], "best_epoch": [r["best_epoch"] for r in runs]}
        for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_macro"):
            M[k] = msd(tm(k))
        M["subject_accuracy"] = msd([r["subject_metrics"]["accuracy"] for r in runs])
        M["subject_bal_accuracy"] = msd([r["subject_metrics"]["balanced_accuracy"] for r in runs])
        M["subject_f1_macro"] = msd([r["subject_metrics"]["f1_macro"] for r in runs])
        M["three_class_f1"] = msd([r["three_class_metrics"]["f1_macro"] for r in runs])
        M["three_class_acc"] = msd([r["three_class_metrics"]["accuracy"] for r in runs])
        M["three_class_auc"] = msd([r["three_class_metrics"]["roc_auc_macro"] for r in runs])
        M["per_class"] = {c: {k: msd([r["test_metrics"]["per_class"][c][k] for r in runs])
                              for k in ("precision", "recall", "f1", "roc_auc")} for c in classes}
        cm = np.sum([np.array(r["test_metrics"]["confusion_matrix"]) for r in runs], 0)
        M["confusion_pooled"] = cm.tolist()
        S["models"][a] = M

    # ------------------------------------------------ significance vs. Hybrid
    rng = np.random.default_rng(12345)
    comps, praw = {}, []
    for b in archs:
        if b == "hybrid":
            continue
        fa = S["models"]["hybrid"]["f1_macro"]["values"]; fb = S["models"][b]["f1_macro"]["values"]
        t = stats.ttest_rel(fa, fb) if len(fa) > 1 else None
        boot = cluster_bootstrap_delta(R["hybrid"], R[b], seeds_common, rng)
        comps[b] = {"delta_f1_seed_mean": float(np.mean(fa) - np.mean(fb)),
                    "paired_t": {"t": float(t.statistic), "p": float(t.pvalue)} if t is not None else None,
                    "cluster_bootstrap": boot}
        praw.append(boot["p_two_sided"])
    for b, padj in zip([b for b in archs if b != "hybrid"], holm(praw)):
        comps[b]["cluster_bootstrap"]["p_holm"] = padj
    S["hybrid_vs"] = comps

    # ------------------------------------------------ MoE routing
    S["routing"] = {}
    for a in ("hybrid", "ghmoe", "ghmoe_conv"):
        if a not in R:
            continue
        rt = np.mean([np.array(R[a][s]["routing_test_per_class"]) for s in seeds_common], 0)   # L,C,E
        tr = R[a][seeds_common[0]]["routing_trace"]
        early = [t for t in tr if t["iter"] >= 0]
        ep = [t for t in tr if t["iter"] < 0]
        maxfrac = lambda f: float(np.max(np.array(f), -1).max())
        # top-2 => each token picks 2 of 4 experts, so uniform f_k = 0.25 and the per-layer max is 0.5 at total collapse
        S["routing"][a] = {"test_per_class_mean": rt.tolist(),
                           "early_max_frac": [(t["iter"], maxfrac(t["f"])) for t in early],
                           "epoch_max_frac": [maxfrac(t["f"]) for t in ep],
                           "class_spread": float(np.abs(rt - rt.mean(1, keepdims=True)).max())}

    json.dump(S, open(os.path.join(RD, "summary.json"), "w"), indent=2, default=float)
    write_md(S, archs)
    figures(S, R, archs, seeds_common, classes)
    print("wrote summary.json / summary.md / figures/rev_*.png")


def fmt(d, k=3):
    return f"{d['mean']:.{k}f} ± {d['sd']:.{k}f}"


def write_md(S, archs):
    L = [f"# OASIS subject-level split, seeds {S['seeds']}\n",
         "| Model | Params | Acc | P | R | F1 | AUC | Subj. bal. acc | 3-class F1 | epochs |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for a in archs:
        M = S["models"][a]
        L.append(f"| {M['label']} | {M['params_M']:.1f} | {fmt(M['accuracy'])} | {fmt(M['precision_macro'])} | "
                 f"{fmt(M['recall_macro'])} | {fmt(M['f1_macro'])} | {fmt(M['roc_auc_macro'])} | "
                 f"{fmt(M['subject_bal_accuracy'])} | {fmt(M['three_class_f1'])} | {M['epochs_run']} |")
    L += ["\n## Hybrid vs baselines (macro F1)\n", "| Baseline | ΔF1 | 95% CI (cluster bootstrap) | p | p (Holm) | paired-t p |",
          "|---|---|---|---|---|---|"]
    for b, c in S["hybrid_vs"].items():
        bo = c["cluster_bootstrap"]
        L.append(f"| {LABEL[b]} | {c['delta_f1_seed_mean']:+.3f} | [{bo['ci95'][0]:+.3f}, {bo['ci95'][1]:+.3f}] | "
                 f"{bo['p_two_sided']:.4f} | {bo['p_holm']:.4f} | {c['paired_t']['p']:.4f} |")
    L += ["\n## Hybrid per class\n", "| Class | P | R | F1 | AUC |", "|---|---|---|---|---|"]
    for c, v in S["models"]["hybrid"]["per_class"].items():
        L.append(f"| {c} | {fmt(v['precision'])} | {fmt(v['recall'])} | {fmt(v['f1'])} | {fmt(v['roc_auc'])} |")
    L.append(f"\nHybrid pooled confusion: {S['models']['hybrid']['confusion_pooled']}")
    for a, r in S["routing"].items():
        L.append(f"\nRouting {a}: early max frac {r['early_max_frac'][:6]} ... per-epoch {[round(x,3) for x in r['epoch_max_frac']]}"
                 f" class spread {r['class_spread']:.3f}")
    open(os.path.join(RD, "summary.md"), "w", encoding="utf-8").write("\n".join(L))


def figures(S, R, archs, seeds, classes):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    cols = {"hybrid": "#c0392b", "vit": "#2e86c1", "swin": "#5dade2", "maxvit": "#85c1e9", "resnet": "#7f8c8d",
            "efficientnet": "#a6a64b", "densenet": "#17a589", "simplecnn": "#8e5b3c", "ghmoe": "#d4ac0d",
            "ghmoe_conv": "#f5cba7"}
    # ---- Fig R1: bars with SD error bars + seed dots
    mets = [("f1_macro", "Macro F1 (slice)"), ("roc_auc_macro", "Macro ROC-AUC (slice)"),
            ("subject_bal_accuracy", "Balanced acc. (subject)")]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    x = np.arange(len(archs))
    for i, (k, t) in enumerate(mets):
        m = [S["models"][a][k]["mean"] for a in archs]; s = [S["models"][a][k]["sd"] for a in archs]
        ax[i].bar(x, m, yerr=s, color=[cols[a] for a in archs], capsize=3, edgecolor="black", linewidth=0.4)
        for j, a in enumerate(archs):
            ax[i].scatter([j] * len(seeds), S["models"][a][k]["values"], s=9, color="black", zorder=3)
        ax[i].set_xticks(x); ax[i].set_xticklabels([SHORT[a] for a in archs], rotation=55, ha="right")
        ax[i].set_title(t); ax[i].set_ylim(0, 1); ax[i].grid(axis="y", alpha=0.3)
    fig.suptitle(f"OASIS, subject-isolated split: mean ± SD over {len(seeds)} seeds (dots = individual seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(FD, "rev_fig4_bars.png"), dpi=200); plt.close(fig)

    # ---- Fig R2: validation curves (all seeds, thin) per model
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a in archs:
        for s in seeds:
            h = R[a][s]["history"]
            ax[0].plot([e["epoch"] for e in h], [e["train_loss"] for e in h], color=cols[a], alpha=0.7, lw=1,
                       label=SHORT[a] if s == seeds[0] else None)
            ax[1].plot([e["epoch"] for e in h], [e["val_f1_macro"] for e in h], color=cols[a], alpha=0.7, lw=1)
    ax[0].set_title("Training loss"); ax[1].set_title("Validation macro F1 (classes present in val)")
    for a_ in ax: a_.set_xlabel("epoch"); a_.grid(alpha=0.3)
    ax[0].legend(ncol=2, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FD, "rev_fig3_training_curves.png"), dpi=200); plt.close(fig)

    # ---- Fig R3: pooled confusion matrix (Hybrid) + best baseline
    best_b = max([a for a in archs if a != "hybrid"], key=lambda a: S["models"][a]["f1_macro"]["mean"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
    for k, a in enumerate(["hybrid", best_b]):
        cm = np.array(S["models"][a]["confusion_pooled"], float); cmn = cm / cm.sum(1, keepdims=True)
        ax[k].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax[k].text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=8,
                           color="white" if cmn[i, j] > 0.55 else "black")
        ax[k].set_xticks(range(len(classes))); ax[k].set_yticks(range(len(classes)))
        ax[k].set_xticklabels([CLS_SHORT[c] for c in classes]); ax[k].set_yticklabels([CLS_SHORT[c] for c in classes])
        ax[k].set_xlabel("predicted"); ax[k].set_ylabel("true"); ax[k].set_title(f"{LABEL[a]} (pooled over seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(FD, "rev_fig5_confusion.png"), dpi=200); plt.close(fig)
    S["best_baseline"] = best_b

    # ---- Fig R7: routing per class + collapse check
    if "hybrid" in S["routing"]:
        rt = np.array(S["routing"]["hybrid"]["test_per_class_mean"])        # L,C,E
        Lr = rt.shape[0]
        fig, ax = plt.subplots(1, Lr + 1, figsize=(4.2 * (Lr + 1), 3.8))
        for l in range(Lr):
            im = ax[l].imshow(rt[l], cmap="viridis", vmin=0.1, vmax=0.4)
            ax[l].set_yticks(range(len(classes))); ax[l].set_yticklabels([CLS_SHORT[c] for c in classes])
            ax[l].set_xticks(range(rt.shape[2])); ax[l].set_xticklabels([f"E{e+1}" for e in range(rt.shape[2])])
            for i in range(rt.shape[1]):
                for j in range(rt.shape[2]):
                    ax[l].text(j, i, f"{rt[l, i, j]:.2f}", ha="center", va="center", fontsize=8, color="white")
            ax[l].set_title(f"Hybrid GH-MoE block {l+1}: f_k per class")
        for a, st in (("hybrid", "-"), ("ghmoe", "--"), ("ghmoe_conv", ":")):
            if a in S["routing"]:
                e = S["routing"][a]["early_max_frac"]
                ax[-1].plot([i for i, _ in e], [v for _, v in e], st, label=SHORT[a])
        ax[-1].axhline(0.25, color="grey", lw=0.8); ax[-1].axhline(0.5, color="red", lw=0.8)
        ax[-1].text(1, 0.255, "uniform (0.25)", fontsize=7); ax[-1].text(1, 0.505, "full collapse (0.50)", fontsize=7, color="red")
        ax[-1].set_ylim(0.2, 0.55); ax[-1].set_xlabel("iteration (epoch 1)"); ax[-1].set_ylabel("max_k f_k (worst layer)")
        ax[-1].set_title("Expert load during early training"); ax[-1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(FD, "rev_fig7_routing.png"), dpi=200); plt.close(fig)


def fig_pipeline_revised():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(12.5, 3.4)); ax.set_xlim(0, 112); ax.set_ylim(0, 24); ax.axis("off")
    steps = [("OASIS-1 axial\nT1 slices\n347 subjects,\n4 classes", "#f3f0e8", "#8a7a55"),
             ("Subject-isolated\n70/15/15 split\n(per class, by\nsubject ID)", "#e8f4ea", "#2e7d32"),
             ("Slice caps\ninside each split\n(1400/300/300)", "#eef3fb", "#3a5a9a"),
             ("Pre-processing:\nresize 224, norm.,\naugment (train)", "#eef3fb", "#3a5a9a"),
             ("GH-MoE ViT /\nHybrid / baselines\n(per-family recipe,\nearly stopping)", "#fdf2e3", "#b5772e"),
             ("Slice + subject-\nlevel metrics,\n3 seeds, bootstrap\nstatistics", "#eef7ee", "#4a824a"),
             ("Grad-CAM +\nROI energy +\nrouting analysis", "#fdeaea", "#a33")]
    w, gap, x = 13.6, 2.2, 1
    for i, (t, fc, ec) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((x, 5), w, 14, boxstyle="round,pad=0.35,rounding_size=1.1", fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, 12, t, ha="center", va="center", fontsize=8.3)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w, 12), (x + w + gap, 12), arrowstyle="-|>", mutation_scale=13, lw=1.2, color="#333"))
        x += w + gap
    fig.tight_layout(); fig.savefig(os.path.join(FD, "rev_fig1_pipeline.png"), dpi=220); plt.close(fig)


if __name__ == "__main__":
    fig_pipeline_revised()
    main()
