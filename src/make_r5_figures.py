# -*- coding: utf-8 -*-
"""Round-5 figures for the OASIS manuscript (M1):
  figures/r5_fig1_workflow.png      cohort flow, protocol, models and endpoints as implemented (src/data_cv.py,
                                    src/train_cv.py, src/analyze_cv.py, src/analyze_r5_stats.py); community-data
                                    experiments drawn as a separate secondary branch
  figures/r5_fig3_architecture.png  GH-MoE block and both model variants drawn from src/model.py and
                                    src/backbones.py; equation labels refer to Supplement S5, Eqs. (S1)-(S12)
Counts are read from results_r5/stats.json (cohort flow verified against the demographic file)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FD = os.path.join(HERE, "figures")
C = {"data": ("#f3f0e7", "#8c7a4f"), "cohort": ("#e8f3e8", "#2e7d32"), "cv": ("#eaf0fa", "#2f5597"),
     "model": ("#fdf2e3", "#b5762a"), "end": ("#fbeaea", "#a93226"), "sec": ("#f2f2f2", "#7f7f7f"),
     "moe": ("#fdf2e3", "#b5762a"), "mon": ("#efe7f6", "#6c3483")}


def box(ax, x, y, w, h, text, kind, fs=9, bold_first=False, ls="-"):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=1.6, ls=ls))
    if bold_first and "\n" in text:
        head, rest = text.split("\n", 1)
        ax.text(x + w / 2, y + h - 1.1, head, ha="center", va="top", fontsize=fs + 0.5, weight="bold")
        ax.text(x + w / 2, y + (h - 2.2) / 2, rest, ha="center", va="center", fontsize=fs, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.35)


def arrow(ax, p, q, style="-|>", ls="-", col="#333333", rad=0.0, lw=1.3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=col, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


# ---------------------------------------------------------------- Fig. 1 workflow
def fig_workflow():
    st = json.load(open(os.path.join(HERE, "results_r5", "stats.json")))
    cf = st["cohort_flow"]; pc = cf["primary_cohort_cdr"]
    fig, ax = plt.subplots(figsize=(15, 9.2)); ax.set_xlim(0, 150); ax.set_ylim(0, 92); ax.axis("off")
    ax.text(2, 89.5, "A  Primary analysis (official OASIS-1 release, CDR-based dementia severity classification)",
            fontsize=12, weight="bold")
    # cohort flow column
    box(ax, 2, 74, 30, 12, f"OASIS-1 cross-sectional\n{cf['participants']} participants (first session, MR1)\n"
        f"{cf['reliability_MR2_sessions_excluded']} repeat (MR2) sessions not used", "data", bold_first=True)
    box(ax, 2, 56, 30, 12, f"CDR recorded\n{cf['with_cdr']} participants\nexcluded: {cf['no_cdr']} without CDR "
        f"(all aged ≤ {cf['no_cdr_max_age']:.0f})", "cohort", bold_first=True)
    box(ax, 2, 35, 30, 16, f"Eligible: age ≥ 60, CDR recorded\n198 subjects (age restriction, not matching)\n"
        f"excluded: {cf['with_cdr_age_lt60']} CDR-labelled aged < 60 (all CDR 0)\n"
        f"CDR 0: {pc['0.0']} · CDR 0.5: {pc['0.5']} · CDR ≥ 1: {pc['1.0'] + pc['2.0']}\n"
        f"({pc['1.0']} × CDR 1, {pc['2.0']} × CDR 2)",
        "cohort", fs=8.4, bold_first=True)
    box(ax, 2, 18, 30, 12, "Image and slice band\nT88 atlas-registered, skull-stripped T1\naxial z = 48–100, step 2 → 27 slices\n"
        "198 × 27 = 5 346 slices", "data", fs=8.6, bold_first=True)
    for y0, y1 in ((74, 68), (56, 50), (36, 30)):
        arrow(ax, (17, y0), (17, y1))
    # CV column
    box(ax, 40, 62, 34, 24, "Subject-level stratified 5-fold CV\nouter test fold: 39–40 subjects\n"
        "(19–20 / 14 / 6 per class)\ninner validation: 15 % of each class\nof the outer-training subjects\n"
        "(12 / 8 / 4) → early stopping on\nvalidation slice macro F1\nno subject in two partitions (asserted)",
        "cv", fs=8.6, bold_first=True)
    box(ax, 40, 18, 34, 38, "Models (same folds, family recipes)\n10 main models:\nHybrid (Swin-T stages 1–3 + 2 GH-MoE\n"
        "blocks), ViT-S/16, Swin-T, MaxViT-T,\nResNet-50, EfficientNet-B0,\nDenseNet-121 (ImageNet-pretrained);\n"
        "Simple CNN, GH-MoE ViT, GH-MoE ViT\n+ conv stem (from scratch)\n\n6 controls: Swin-T + 2 dense blocks\n"
        "(param.-matched), Hybrid −gate, −MoE,\n−fusion, −monitor; ViT-Ti + conv stem\n\n2 regularised: Swin-T, Hybrid",
        "model", fs=8.3, bold_first=True)
    arrow(ax, (32, 24), (40, 30)); arrow(ax, (32, 43), (40, 68)); arrow(ax, (57, 62), (57, 56))
    # endpoints column
    box(ax, 82, 66, 32, 20, "Declared primary endpoint\nslice-level macro F1 on pooled\nout-of-fold predictions\n"
        "(5 346 slices, 198 subjects)\n95 % CI: class-stratified\nsubject-cluster bootstrap", "end", fs=8.6, bold_first=True)
    box(ax, 82, 40, 32, 22, "Secondary endpoints\nsubject-level staging: mean of 27\nprobability vectors → 3-class macro F1,\n"
        "balanced accuracy, 3 × 3 confusion,\nper-class sensitivity / precision\nbinary subject AUC: CDR 0 vs. CDR > 0\n"
        "calibration: ECE, Brier, temperature\nscaling (fitted on validation)", "end", fs=8.3, bold_first=True)
    box(ax, 82, 18, 32, 18, "Comparisons\npaired subject-bootstrap ΔF1,\nHolm within declared families,\n"
        "post hoc TOST (±0.03 / ±0.05),\nsimultaneous bounds; seed and\nsplit repeats for six key models", "end",
        fs=8.3, bold_first=True)
    arrow(ax, (74, 74), (82, 76)); arrow(ax, (74, 37), (82, 50)); arrow(ax, (74, 27), (82, 27))
    # secondary branch
    ax.plot([120, 120], [4, 88], color="#999999", lw=1, ls=":")
    ax.text(122, 89.5, "B  Secondary experiments\n(community slice set)", fontsize=11, weight="bold", va="top")
    box(ax, 122, 60, 26, 20, "Community 224 × 224 slices\n(redistributed OASIS-1)\nfolder labels are proxy labels;\n"
        "147 subjects without CDR\nlabelled 'non-demented' (not\nclinically assessed CDR 0)", "sec", fs=8.3, bold_first=True, ls="--")
    box(ax, 122, 34, 26, 22, "Age-confound analysis\nall ages vs. age ≥ 60,\nsubject-level 5-fold CV\n(Swin-T, ResNet-50, Hybrid,\n"
        "GH-MoE + conv stem)", "sec", fs=8.3, bold_first=True, ls="--")
    box(ax, 122, 8, 26, 22, "Controlled leakage\nslice- vs. subject-level split;\nthree-class repeat with fixed\n"
        "evaluation slices and equal\ntraining budgets (3 seeds)", "sec", fs=8.3, bold_first=True, ls="--")
    arrow(ax, (135, 60), (135, 56)); arrow(ax, (135, 34), (135, 30))
    ax.text(2, 6, "Not reported by this protocol: segmentation, Dice / Jaccard, biomarker-confirmed AD pathology or "
            "longitudinal progression.", fontsize=8.5, style="italic", color="#555555")
    fig.savefig(os.path.join(FD, "r5_fig1_workflow.png"), dpi=220, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- Fig. 3 architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(18, 10.5)); ax.set_xlim(0, 180); ax.set_ylim(0, 100); ax.axis("off")
    fs = 8
    box(ax, 1, 72, 31, 15, "Hybrid (25.4 M)\nSwin-T stages 1–3, ImageNet-1k weights\n(timm swin_tiny_patch4_window7_224)\n"
        "→ 14 × 14 × 384 feature map\n1 × 1 conv W_p (384 → 384) + E_pos", "cv", fs=fs, bold_first=True)
    box(ax, 1, 51, 31, 15, "GH-MoE ViT (scratch, 9.8 / 9.9 M)\n16 × 16 patchify conv, or conv stem\n"
        "4 × (3 × 3 stride-2 conv-BN-ReLU)\n+ 1 × 1 conv → 14 × 14 × 192, + E_pos", "cv", fs=fs, bold_first=True)
    box(ax, 1, 30, 31, 14, "Block input (S1)\nX₀ ∈ ℝ^(N×D), N = 196 tokens\nm₀ ∈ ℝ^(1×D): learned monitor token\n"
        "D = 384 (Hybrid), 192 (GH-MoE ViT)", "data", fs=fs, bold_first=True)
    box(ax, 1, 8, 31, 14, "Input slice\n224 × 224, grey replicated to\n3 channels, (x − 0.5) / 0.5", "data", fs=fs, bold_first=True)
    arrow(ax, (16, 22), (16, 30)); arrow(ax, (16, 72), (16, 66.5), ls="--", col="#888888"); arrow(ax, (16, 51), (16, 44))
    ax.text(17, 68.5, "or", fontsize=8, color="#666666")
    ax.add_patch(FancyBboxPatch((37, 3), 100, 88, boxstyle="round,pad=0.3,rounding_size=1.5", fc="none", ec="#888888",
                                lw=1.4, ls="--"))
    ax.text(87, 93.5, "GH-MoE block ℓ = 1 … L   (L = 2 in the Hybrid, 6 in GH-MoE ViT); X_ℓ and m_ℓ feed block ℓ + 1",
            ha="center", fontsize=11, style="italic")
    arrow(ax, (32, 37), (41, 37)); ax.text(33, 38.5, "X_(ℓ−1)", fontsize=8.5)
    box(ax, 41, 30, 24, 14, "Local window attention (S2)\nL_ℓ = X_(ℓ−1)\n+ W-MSA(LN₁(X_(ℓ−1)))\n7 × 7-token windows",
        "cv", fs=fs, bold_first=True)
    box(ax, 41, 62, 24, 17, "Monitor read (S3)\ncross-attention:\nquery LN₂(m_(ℓ−1)),\nkeys / values LN₂(L_ℓ)\n"
        "of all N tokens (no pooling)\nm_ℓ = m_(ℓ−1) + MHA(·)", "mon", fs=fs, bold_first=True)
    arrow(ax, (30, 44), (41, 70), rad=-0.25, col="#6c3483"); ax.text(33.2, 47, "m_(ℓ−1)", fontsize=8.5, color="#6c3483")
    arrow(ax, (53, 44), (53, 62), col="#6c3483"); ax.text(54, 52, "K, V", fontsize=8, color="#6c3483")
    box(ax, 71, 30, 24, 14, "Global self-attention (S4)\nG̃_ℓ = MSA(LN₃(L_ℓ))\nover all N tokens", "cv", fs=fs, bold_first=True)
    arrow(ax, (65, 37), (71, 37))
    box(ax, 71, 62, 24, 17, "Monitor gate (S5)\ng_ℓ = σ(m_ℓ W_g + b_g)\nG_ℓ = L_ℓ + g_ℓ ⊙ G̃_ℓ\n"
        "one gate vector\nper image", "mon", fs=fs, bold_first=True)
    arrow(ax, (65, 70), (71, 70), col="#6c3483")
    arrow(ax, (83, 62), (83, 44), col="#6c3483"); ax.text(84, 52, "g_ℓ ⊙", fontsize=8.5, color="#6c3483")
    box(ax, 101, 60, 34, 21, "Router (S6–S7)\np = softmax(SwiGLU_r(LN₄(G_ℓ))) ∈ ℝ⁴,\nrouter hidden width 2D\n"
        "Top-2 set K; w̃_k = p_k / Σ_(j∈K) p_j\nTop-2 indices carry no gradient;\ngradients reach the router through\n"
        "w̃_k of the selected experts and P̄ in L_aux", "moe", fs=7.8, bold_first=True)
    box(ax, 101, 28, 34, 17, "Top-2 MoE (S8)\nH_ℓ = G_ℓ + Σ_(k∈K) w̃_k FFN_k(LN₄(G_ℓ))\n4 SwiGLU experts, hidden width 2D;\n"
        "computed densely, masked to Top-2", "moe", fs=fs, bold_first=True)
    arrow(ax, (95, 37), (101, 37)); ax.text(96, 38.5, "G_ℓ", fontsize=8.5)
    arrow(ax, (97.5, 37.5), (103, 60), rad=-0.25)
    arrow(ax, (118, 60), (118, 45), col="#b5762a"); ax.text(119, 52, "w̃_k", fontsize=8.5, color="#b5762a")
    box(ax, 71, 6, 30, 14, "Local–global fusion (S9)\nX_ℓ = [L_ℓ ; H_ℓ] W_f + b_f,\nW_f ∈ ℝ^(2D×D)", "cohort", fs=fs, bold_first=True)
    arrow(ax, (53, 30), (72, 16), rad=0.15, col="#2e7d32"); ax.text(53, 19, "path 1: L_ℓ", fontsize=8.5, color="#2e7d32")
    arrow(ax, (118, 28), (100, 16), rad=-0.15, col="#2e7d32"); ax.text(113, 19, "path 2: H_ℓ", fontsize=8.5, color="#2e7d32")
    box(ax, 106, 5, 27, 12, "Auxiliary loss (S10)\nTop-2 Switch-style, token-\nnormalised f_k; mean over blocks", "moe", fs=7.8, bold_first=True)
    arrow(ax, (71, 9), (34, 31), rad=-0.3, ls="--", col="#444444"); ax.text(40, 14, "X_ℓ → next block", fontsize=8.5)
    arrow(ax, (53, 79), (30, 43), rad=0.35, ls="--", col="#6c3483"); ax.text(36, 84, "m_ℓ → next block", fontsize=8.5, color="#6c3483")
    box(ax, 142, 54, 36, 22, "Head after block L (S11)\nX̂ = LN(X_L)\nz = ([m_L ; mean_n X̂_n] W_hf + b_hf) W_h + b_h\n"
        "W_hf ∈ ℝ^(2D×D), W_h ∈ ℝ^(D×3)\n(−monitor control: mean token only)", "end", fs=fs, bold_first=True)
    box(ax, 142, 24, 36, 18, "Training loss (S12)\nclass-weighted cross-entropy,\nlabel smoothing 0.05, + λ L_aux\n(λ = 0.01)",
        "end", fs=fs, bold_first=True)
    ax.plot([86, 86, 139.5, 139.5], [6, 1, 1, 58], color="#444444", lw=1.3); arrow(ax, (139.5, 58), (142, 58), col="#444444")
    ax.text(140, 46, "X_L", fontsize=9)
    arrow(ax, (58, 79), (142, 72), rad=-0.22, col="#6c3483"); ax.text(120, 89, "m_L", fontsize=9, color="#6c3483")
    arrow(ax, (160, 54), (160, 42)); arrow(ax, (133, 11), (150, 24), rad=0.2, col="#b5762a")
    fig.savefig(os.path.join(FD, "r5_fig3_architecture.png"), dpi=220, bbox_inches="tight"); plt.close(fig)


SH = {"hybrid": "Hybrid", "vit": "ViT-S", "swin": "Swin-T", "maxvit": "MaxViT-T", "resnet": "ResNet-50",
      "efficientnet": "EffNet-B0", "densenet": "DenseNet-121", "simplecnn": "Simple CNN", "ghmoe": "GH-MoE ViT",
      "ghmoe_conv": "conv-stem GH-MoE", "swin_dense": "Swin-T + std. blocks", "hybrid_nogate": "Hybrid −gate",
      "hybrid_dense": "Hybrid −MoE", "hybrid_nofusion": "Hybrid −fusion", "hybrid_nomonitor": "Hybrid −monitor",
      "vit_tiny_conv": "conv-stem ViT-Ti"}


def fig_forest():
    """full-width forest plot of families F1-F3 (B = 10 000), large labels (Fig. 5)."""
    st = json.load(open(os.path.join(HERE, "results_r5", "stats.json")))
    groups = [("hybrid_centred", "F1: Hybrid vs. main models"), ("convstem_centred", "F2: conv-stem GH-MoE vs. main models (post hoc)"),
              ("mechanism", "F3: component ablations")]
    rows = []
    for fam, title in groups:
        rows.append(("title", title, None))
        for d in st["families"][fam]["0"]:
            rows.append(("row", f"{SH[d['a']]} − {SH[d['b']]}", d))
    fig, ax = plt.subplots(figsize=(11, 0.36 * len(rows) + 1.2))
    ax.axvspan(-0.05, 0.05, color="#dfe9f5", zorder=0); ax.axvline(0, color="#555555", lw=1)
    y = len(rows); yt, yl = [], []
    for kind, lab, d in rows:
        y -= 1
        if kind == "title":
            ax.text(-0.098, y, lab, fontsize=11.5, weight="bold", va="center"); continue
        col = "#a93226" if d["p_holm"] < 0.05 else "#1f3b63"
        ax.errorbar(d["delta"], y, xerr=[[d["delta"] - d["ci95"][0]], [d["ci95"][1] - d["delta"]]], fmt="o",
                    color=col, mfc=col if d["equiv_0.05"] else "white", ms=7, capsize=3, lw=1.6)
        yt.append(y); yl.append(lab)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=11); ax.set_xlim(-0.1, 0.13); ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("Δ slice macro F1 (A − B), 95% percentile CI, paired subject bootstrap (B = 10,000)", fontsize=11.5)
    ax.tick_params(axis="x", labelsize=11); ax.grid(axis="x", alpha=0.3)
    ax.text(0.0, len(rows) - 0.5, "±0.05 margin", ha="center", fontsize=9.5, color="#1f3b63")
    fig.tight_layout(); fig.savefig(os.path.join(FD, "r5_fig_forest.png"), dpi=220); plt.close(fig)


def fig_main():
    """Fig. 4: slice macro F1 (declared endpoint) and subject-level staging, with computed reference values."""
    cv = json.load(open(os.path.join(HERE, "results_cv", "summary_cv.json")))["t88m_age60"]["models"]
    st = json.load(open(os.path.join(HERE, "results_r5", "stats.json"))); base = st["baselines"]
    archs = ["hybrid", "vit", "swin", "maxvit", "resnet", "efficientnet", "densenet", "simplecnn", "ghmoe", "ghmoe_conv"]
    x = np.arange(len(archs))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    panels = (("Slice macro F1 (declared endpoint)", [cv[a]["f1_macro"] for a in archs], [cv[a]["f1_ci95"] for a in archs],
               base["macro_f1_uniform_random_slice"], "uniform random labels"),
              ("Subject-level macro F1 (secondary)", [st["subject"][a]["f1_macro"] for a in archs],
               [st["subject"][a]["ci95"]["f1_macro"] for a in archs], base["macro_f1_uniform_random_subject"], "uniform random labels"),
              ("Subject AUC, CDR 0 vs. CDR > 0", [st["subject"][a]["auc_cdr0_vs_rest"] for a in archs],
               [st["subject"][a]["ci95"]["auc_cdr0_vs_rest"] for a in archs], 0.5, "chance"))
    for i, (t, v, c, ref, rl) in enumerate(panels):
        ax[i].bar(x, v, color=["#a93226" if a == "hybrid" else "#7f8c8d" if a in ("resnet", "efficientnet", "densenet") else
                              "#2f5597" if a in ("vit", "swin", "maxvit") else "#d4ac0d" for a in archs], edgecolor="black", lw=0.5)
        ax[i].errorbar(x, v, yerr=[[vv - cc[0] for vv, cc in zip(v, c)], [cc[1] - vv for vv, cc in zip(v, c)]],
                       fmt="none", ecolor="black", capsize=3)
        ax[i].axhline(ref, color="grey", ls="--", lw=1); ax[i].text(len(archs) - 0.5, ref - 0.015, rl, ha="right", va="top", fontsize=9.5, color="#333333", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
        ax[i].set_xticks(x); ax[i].set_xticklabels([SH[a] for a in archs], rotation=50, ha="right", fontsize=10.5)
        ax[i].set_title(t, fontsize=12); ax[i].set_ylim(0, 0.9 if i < 2 else 1); ax[i].grid(axis="y", alpha=0.3)
        ax[i].tick_params(axis="y", labelsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(FD, "r5_fig_main.png"), dpi=220); plt.close(fig)


if __name__ == "__main__":
    import numpy as np
    fig_workflow(); fig_architecture(); fig_forest(); fig_main(); print("ok")
