# -*- coding: utf-8 -*-
"""Figures for the IEEE Access revision (round 1). Static journal figures, matplotlib. Colours: the first three
slots of a validated categorical palette (blue, orange, aqua: all-pairs CVD-safe), text and axes in neutral inks.
Each function reads the analysis JSON it plots; nothing is simulated.
Usage: python src/make_ra1_figures.py   (writes figures/ra1_*.png for whatever results exist)"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FD = os.path.join(HERE, "figures"); RA = os.path.join(HERE, "results_ra1")
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False})
SH = {"hybrid": "Hybrid", "vit": "ViT-S", "swin": "Swin-T", "maxvit": "MaxViT-T", "resnet": "ResNet-50",
      "efficientnet": "EffNet-B0", "densenet": "DenseNet-121", "simplecnn": "Simple CNN", "ghmoe": "GH-MoE ViT",
      "ghmoe_conv": "conv-stem GH-MoE", "swin_dense": "Swin-T + std blocks", "vol3d": "3-D CNN"}
SEVEN = ["hybrid", "vit", "swin", "maxvit", "resnet", "efficientnet", "densenet"]


def J(name):
    f = os.path.join(RA, name)
    return json.load(open(f)) if os.path.exists(f) else None


def save(fig, name):
    fig.savefig(os.path.join(FD, name), dpi=220, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ Fig. 1 workflow
def fig_workflow():
    fig, ax = plt.subplots(figsize=(12.5, 5.0)); ax.set_xlim(0, 125); ax.set_ylim(0, 50); ax.axis("off"); ax.grid(False)

    def box(x, y, w, h, t, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc="white", ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.6, color=INK)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.0, color=INK2))
    ax.text(1, 48, "A  Internal evaluation (OASIS-1)", fontsize=9, fontweight="bold", color=INK)
    row = [("OASIS-1 release\n416 participants\nofficial T88 images,\nfixed atlas brain mask", C1),
           ("Age ≥ 60, CDR recorded\n198 participants\nCDR 0 / 0.5 / ≥ 1\n98 / 70 / 30", C1),
           ("27 axial slices\nz = 48–100\n(MTL → lateral\nventricles)", C1),
           ("Participant-disjoint\nstratified 5-fold CV\n+ 15 % inner\nvalidation", C1),
           ("18 networks, non-neural\nbaselines, ordinal heads,\naggregation, MIL,\n3-D CNN", C3),
           ("Paired subject bootstrap\nHolm families, TOST,\nminimum detectable\ndifference", C3)]
    w, g, x = 18.2, 2.3, 1
    for i, (t, ec) in enumerate(row):
        box(x, 28, w, 16, t, ec)
        if i < len(row) - 1:
            arrow(x + w + 0.3, 36, x + w + g - 0.3, 36)
        x += w + g
    ax.text(1, 22, "B  External validation and diagnostics", fontsize=9, fontweight="bold", color=INK)
    row2 = [("OASIS-2 first visits\n150 participants\nraw MPRAGE scans", C2),
            ("Re-implemented T88\npipeline (ANTs): average,\nN4, affine, atlas mask;\noverlap with OASIS-1 removed", C2),
            ("Full-cohort models\n(trained on all 198)\napplied unchanged", C2),
            ("Pipeline shift: same\nOASIS-1 test subjects,\nofficial vs re-implemented\npreprocessing", C2),
            ("Sex-stratified analysis,\nrouting interventions,\nsparse Top-2 timing", C3),
            ("AUC registry:\nevery AUC with level,\ncontrast and score", C3)]
    x = 1
    for i, (t, ec) in enumerate(row2):
        box(x, 2, w, 16, t, ec)
        if i < 2:
            arrow(x + w + 0.3, 10, x + w + g - 0.3, 10)
        x += w + g
    save(fig, "ra1_fig1_workflow.png")


# ------------------------------------------------------------------ resolution limit
def fig_resolution():
    R = J("resolution.json"); V = J("voxel.json")
    if R is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    fams = [("hybrid_centred", "F1 Hybrid vs main"), ("convstem_centred", "F2 conv-stem vs main"),
            ("mechanism", "F3 ablations"), ("regularisation", "F4 regularisation")]
    y = 0; yt, yl = [], []
    for fam, lab in fams:
        rows = R["families"][fam]["rows"]
        d = np.array([abs(r["delta"]) for r in rows]); se = np.array([r["se"] for r in rows])
        ax[0].scatter(d, np.full(len(d), y) + np.linspace(-0.18, 0.18, len(d)), s=16, color=C1, zorder=3)
        ax[0].scatter(2.8 * se, np.full(len(d), y) + np.linspace(-0.18, 0.18, len(d)), s=16, marker="|", color=INK2, zorder=3)
        yt.append(y); yl.append(lab); y += 1
    if V and "voxel_lr" in V:
        rows = V["voxel_lr"]["family_main_vs_baseline_slice"]
        d = np.array([abs(r["delta"]) for r in rows]); se = np.array([r["se"] for r in rows])
        ax[0].scatter(d, np.full(len(d), y) + np.linspace(-0.18, 0.18, len(d)), s=16, color=C1, zorder=3)
        ax[0].scatter(2.8 * se, np.full(len(d), y) + np.linspace(-0.18, 0.18, len(d)), s=16, marker="|", color=INK2, zorder=3)
        yt.append(y); yl.append("F6 networks vs voxel LR"); y += 1
    mdd = R["families"]["hybrid_centred"]["mdd_unadjusted"]
    ax[0].axvline(mdd, color=C2, lw=1.2, ls="--")
    ax[0].text(mdd + 0.002, -0.42, f"median MDD {mdd:.3f}", color=INK, fontsize=7.5, va="top")
    ax[0].set_yticks(yt); ax[0].set_yticklabels(yl); ax[0].invert_yaxis(); ax[0].set_xlim(0, 0.12)
    ax[0].set_xlabel("|Δ slice macro F1|  (dots: observed;  ticks: MDD of that comparison)")
    ax[0].set_title("Observed differences vs. detectable differences", fontsize=9, color=INK, loc="left")
    dl = np.linspace(0.01, 0.06, 60); zz = 1.959964 + 0.841621
    for lvl, col, lab in (("slice", C1, "slice level"), ("subject", C2, "subject level")):
        se = R["families"]["hybrid_centred"]["se_median"] if lvl == "slice" else R["subject_level"]["hybrid_centred"]["se_median"]
        ax[1].plot(dl, 198 * (zz * se / dl) ** 2, color=col, lw=2, label=lab)
    ax[1].axhline(198, color=INK2, lw=0.8, ls=":"); ax[1].text(0.0405, 230, "this cohort (198)", fontsize=7.5, color=INK2)
    ax[1].set_yscale("log"); ax[1].set_xlabel("difference in macro F1 to detect (80 % power, α = 0.05)")
    ax[1].set_ylabel("participants needed"); ax[1].legend(loc="upper right")
    ax[1].set_title("Cohort size needed (SE ∝ 1/√n)", fontsize=9, color=INK, loc="left")
    fig.tight_layout(); save(fig, "ra1_fig_resolution.png")


# ------------------------------------------------------------------ MoE probes
def fig_moe():
    M = J("moe_probe.json")
    if M is None or "timing" not in M:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.5), gridspec_kw={"width_ratios": [1.4, 1]})
    modes = ["learned", "top1", "uniform", "random2", "permuted", "single0", "single1", "single2", "single3",
             "drop0", "drop1", "drop2", "drop3"]
    lab = ["learned Top-2", "Top-1", "all 4, equal", "random 2", "permuted", "only e1", "only e2", "only e3", "only e4",
           "drop e1", "drop e2", "drop e3", "drop e4"]
    x = np.arange(len(modes))
    for k, (a, col, nm) in enumerate((("hybrid", C1, "Hybrid"), ("ghmoe_conv", C2, "conv-stem GH-MoE ViT"))):
        I = M[a]["interventions"]
        agr = [I[m]["agreement_with_learned"] if "agreement_with_learned" in I[m] else np.mean([r["agreement_with_learned"] for r in I[m]["runs"]]) for m in modes]
        ax[0].bar(x + (k - 0.5) * 0.38, 100 * (1 - np.array(agr)), width=0.36, color=col, label=nm)
    ax[0].set_xticks(x); ax[0].set_xticklabels(lab, rotation=45, ha="right")
    ax[0].set_ylabel("slices whose predicted class changes (%)"); ax[0].legend(loc="upper left")
    ax[0].set_title("Routing replaced at test time (fold-0 test set, 1,080 slices)", fontsize=9, color=INK, loc="left")
    T = M["timing"]; cats, dense, sparse = [], [], []
    for dv, bs in (("cuda", "bs1"), ("cuda", "bs27"), ("cpu", "bs1"), ("cpu", "bs27")):
        r = T[dv][bs]; cats.append(f"{'GPU' if dv == 'cuda' else 'CPU'}, batch {bs[2:]}")
        dense.append(r["moe_dense_masked"]["model"]["median_ms"]); sparse.append(r["moe_sparse_dispatch"]["model"]["median_ms"])
    rel = 100 * (np.array(sparse) / np.array(dense) - 1)
    ax[1].barh(np.arange(4), rel, color=[C1 if v < 0 else C2 for v in rel], height=0.5)
    for i, v in enumerate(rel):
        ax[1].text(v + (0.4 if v >= 0 else -0.4), i, f"{v:+.1f} %", va="center", ha="left" if v >= 0 else "right", fontsize=7.5, color=INK)
    ax[1].axvline(0, color=INK2, lw=0.8); ax[1].set_yticks(np.arange(4)); ax[1].set_yticklabels(cats); ax[1].invert_yaxis()
    lim = max(10, np.abs(rel).max() * 1.6); ax[1].set_xlim(-lim, lim)
    ax[1].set_xlabel("whole-model latency, sparse vs dense Top-2 (%)")
    ax[1].set_title("True sparse dispatch (Hybrid)", fontsize=9, color=INK, loc="left")
    fig.tight_layout(); save(fig, "ra1_fig_moe.png")


# ------------------------------------------------------------------ sex
def fig_sex():
    S = J("sex.json")
    if S is None:
        return
    E = J("external.json")
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    models = [a for a in SEVEN + ["swin_dense"] if a in S["models"]]
    y = np.arange(len(models))
    for k, (sx, col, nm) in enumerate((("female", C1, "women"), ("male", C2, "men"))):
        v = [S["models"][a][sx]["auc_binary"] for a in models]
        ax[0].scatter(v, y + (k - 0.5) * 0.25, color=col, s=24, label=f"{nm} (OASIS-1, n = {S['models']['hybrid'][sx]['n']})", zorder=3)
    if E and E.get("sex", {}).get("pooled"):
        for k, (sx, col) in enumerate((("female", C1), ("male", C2))):
            v = [E["sex"][a][sx]["auc_binary"] if a in E["sex"] else np.nan for a in models]
            ax[0].scatter(v, y + (k - 0.5) * 0.25, facecolor="white", edgecolor=col, s=24, zorder=3,
                          label=f"{'women' if sx == 'female' else 'men'} (OASIS-2)")
    ax[0].axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax[0].set_yticks(y); ax[0].set_yticklabels([SH[a] for a in models]); ax[0].invert_yaxis()
    ax[0].set_xlabel("participant-level AUC, CDR 0 vs CDR > 0"); ax[0].legend(loc="lower left", fontsize=7)
    ax[0].set_title("AUC by sex", fontsize=9, color=INK, loc="left")
    # within-class male-vs-female score shift (AUC that a man scores higher than a woman of the same class)
    w = np.array([S["models"][a]["within_class_male_vs_female_auc"] for a in models])
    for c, (col, nm) in enumerate(((C1, "CDR 0"), (C2, "CDR 0.5"), (C3, "CDR ≥ 1"))):
        ax[1].scatter(w[:, c], y + (c - 1) * 0.22, color=col, s=20, label=nm, zorder=3)
    ax[1].axvline(0.5, color=INK2, lw=0.8, ls=":"); ax[1].set_yticks(y); ax[1].set_yticklabels([]); ax[1].invert_yaxis()
    ax[1].set_xlabel("P(man's dementia score > woman's), same CDR class"); ax[1].legend(loc="lower left", fontsize=7)
    ax[1].set_title("Where the gap comes from", fontsize=9, color=INK, loc="left")
    fig.tight_layout(); save(fig, "ra1_fig_sex.png")


# ------------------------------------------------------------------ external
def fig_external():
    E = J("external.json")
    if E is None or not E.get("models"):
        return
    keys = [(f"nominal_full/{a}_full", a) for a in SEVEN + ["swin_dense", "simplecnn", "ghmoe_conv"]]
    keys += [("vol3d_full/vol3d_full", "vol3d")]
    keys = [(k, a) for k, a in keys if k in E["models"]]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    y = np.arange(len(keys))
    for j, (m, ci_k, lab) in enumerate((("auc_binary", "auc_binary", "participant AUC, CDR 0 vs CDR > 0"), ("f1", "f1", "participant macro F1"))):
        ext = [E["models"][k][m] for k, _ in keys]; lo = [E["models"][k]["ci95"][ci_k][0] for k, _ in keys]
        hi = [E["models"][k]["ci95"][ci_k][1] for k, _ in keys]
        ax[j].errorbar(ext, y + 0.12, xerr=[np.array(ext) - lo, np.array(hi) - ext], fmt="o", color=C2, ms=4, lw=1,
                       label=f"OASIS-2, independent participants (n = {sum(v['n'] for k, v in E['cohort'].items() if isinstance(v, dict))}; external)")
        G3 = (J("aggregation.json") or {}).get("vol3d", {}).get("seed0", {})
        intl = [G3.get({"auc_binary": "subject_auc_binary", "f1": "subject_f1"}[m], np.nan) if a == "vol3d"
                else E["internal_reference"].get(a, {}).get(m, np.nan) for _, a in keys]
        ax[j].scatter(intl, y - 0.12, color=C1, s=18, label="OASIS-1 (cross-validated)", zorder=3)
        lk = E.get("overlap_leakage", {})
        if lk:
            lv = [lk.get(a, {}).get(m, np.nan) for _, a in keys]
            nlk = next(iter(lk.values()))["n"]
            ax[j].scatter(lv, y, facecolor="white", edgecolor=INK2, s=18, zorder=3,
                          label=f"OASIS-2 participants also in OASIS-1 (n = {nlk}; seen in training)")
        ax[j].set_yticks(y); ax[j].set_yticklabels([SH[a] for _, a in keys] if j == 0 else []); ax[j].invert_yaxis()
        ax[j].set_xlabel(lab); ax[j].axvline(0.5 if m == "auc_binary" else 0.333, color=INK2, lw=0.8, ls=":")
    h, l = ax[0].get_legend_handles_labels()
    order = [l.index(x) for x in sorted(l, key=lambda t: (not t.startswith("OASIS-1"), not t.startswith("OASIS-2, indep")))]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1]); save(fig, "ra1_fig_external.png")


# ------------------------------------------------------------------ evaluation variants
def fig_variants():
    O = J("ordinal.json"); G = J("aggregation.json")
    if O is None or G is None:
        return
    rows = []
    for a, v in O.get("paired", {}).items():
        rows.append((f"CORAL ordinal head, {SH[a]}", v["subject_f1_delta"], v["subject_f1_ci95"]))
    for a in ("hybrid", "resnet", "swin_dense"):
        r = G["rules"].get(a, {})
        for rule, nm in (("median", "median"), ("geometric", "geometric mean"), ("majority", "majority vote"), ("central9", "central 9 slices")):
            if rule in r:
                rows.append((f"{nm} aggregation, {SH[a]}", r[rule]["delta_vs_mean"], r[rule]["delta_ci95"]))
    for a, v in G.get("mil", {}).items():
        if "ci95" in v:
            rows.append((f"attention MIL, {SH[a]}", v["delta_vs_mean_aggregation"], v["ci95"]))
    v3 = G.get("vol3d", {}).get("seed0", {}).get("paired_subject_f1", {})
    for a, v in v3.items():
        rows.append((f"3-D CNN vs {SH[a]} (mean aggregation)", v["delta"], v["ci95"]))
    fig, ax = plt.subplots(figsize=(7.2, 0.24 * len(rows) + 1.0))
    y = np.arange(len(rows))
    for i, (lab, d, c) in enumerate(rows):
        col = C3 if lab.startswith("CORAL") else (C1 if "aggregation" in lab and "3-D" not in lab else C2)
        ax.errorbar(d, i, xerr=[[d - c[0]], [c[1] - d]], fmt="o", color=col, ms=4, lw=1)
    ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5); ax.invert_yaxis()
    ax.set_xlabel("Δ participant macro F1 vs the same nominal model\nwith mean aggregation (95% CI)")
    fig.tight_layout(); save(fig, "ra1_fig_variants.png")


def main():
    os.makedirs(FD, exist_ok=True)
    for f in (fig_workflow, fig_resolution, fig_moe, fig_sex, fig_external, fig_variants):
        try:
            f(); print("ok", f.__name__)
        except Exception as e:
            print("FAILED", f.__name__, repr(e))


if __name__ == "__main__":
    main()
