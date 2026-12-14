# -*- coding: utf-8 -*-
"""Generate the OASIS-specific figures for the journal manuscript:
  Fig 2  GH-MoE ViT architecture schematic (detailed, equation-labelled)
  Fig 3  training curves (loss, val-F1, val-AUC) per model, OASIS
  Fig 4  OASIS-only comparison bar chart (F1 / ROC-AUC)
  Fig 5  confusion matrix heatmap, best model (Hybrid), OASIS
  Fig 6  Grad-CAM panel, best model (Hybrid), OASIS, correct vs misclassified
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import confusion_matrix

R = "results"; F = "figures"; os.makedirs(F, exist_ok=True)
CLASSES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
ARCHS = ["vit", "swin", "maxvit", "hybrid", "ghmoe", "resnet", "efficientnet", "densenet", "simplecnn"]
LABELS = {"vit": "ViT-S", "swin": "Swin-T", "maxvit": "MaxViT-T",
         "hybrid": "Hybrid (Swin+GH-MoE)", "ghmoe": "GH-MoE ViT (scratch)",
         "resnet": "ResNet-50", "efficientnet": "EfficientNet-B0",
         "densenet": "DenseNet-121", "simplecnn": "Simple CNN (scratch)"}
COLORS = {"vit": "#4C72B0", "swin": "#55A868", "maxvit": "#C44E52",
         "hybrid": "#8172B2", "ghmoe": "#CCB974", "resnet": "#777777",
         "efficientnet": "#999933", "densenet": "#3d8f8f", "simplecnn": "#b5651d"}


# ---------------------------------------------------------------- Fig 2: architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(12, 7.1)); ax.set_xlim(0, 120); ax.set_ylim(-5, 62); ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3fb", ec="#3a5a9a", fs=8.3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.1",
                                    fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2, style="-|>", color="#333", lw=1.2, connectionstyle=None):
        kw = dict(arrowstyle=style, mutation_scale=12, lw=lw, color=color)
        if connectionstyle:
            kw["connectionstyle"] = connectionstyle
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), **kw))

    box(2, 25, 14, 10, "MRI slice\n224x224x3\n(Fig. 1)")
    box(18, 25, 15, 10, "Patch\nEmbedding\nEq. (1)")
    arrow(16, 30, 18, 30)

    # repeated block outline
    ax.add_patch(FancyBboxPatch((36, 3), 60, 52, boxstyle="round,pad=0.6,rounding_size=1.5",
                                fc="none", ec="#999", lw=1.3, linestyle="--"))
    ax.text(66, 57.3, "GH-MoE block  x  L   (L = 6 in GH-MoE ViT; L = 2 in the Hybrid's fusion head)",
           ha="center", fontsize=8.8, style="italic")

    # left column: local path (top -> straight down to fusion, never crosses)
    box(40, 42, 17, 9, "Local Window\nAttention\nEq. (2)")
    box(40, 12, 17, 9, "Local-Global\nFeature Fusion\nEq. (10)", fc="#eef7ee", ec="#4a824a")
    arrow(48.5, 42, 48.5, 21, connectionstyle="arc3,rad=0")           # local skip -> fusion

    # right column: global / MoE path
    box(63, 42, 17, 9, "Monitor token:\nglobal summary\nEq. (3)")
    box(63, 30, 17, 9, "Monitor-Gated\nGlobal Attention\nEq. (4)-(5)")
    box(86, 30, 8, 9, "SwiGLU\nGate\nEq. (6)", fs=7.6)
    box(63, 18, 31, 9, "Mixture-of-Experts: Top-2 differentiable\nrouting + load-balancing loss   Eq. (7)-(9)",
        fc="#fdf2e3", ec="#b5772e", fs=7.8)

    arrow(57, 46.5, 63, 46.5)                                          # local -> monitor (reads local)
    arrow(71.5, 42, 71.5, 39)                                         # monitor -> global attn (gate)
    arrow(57, 42, 63, 35)                                             # local -> global attn (keys/values)
    arrow(80, 34.5, 86, 34.5)                                         # global attn -> swiglu gate
    arrow(90, 30, 82, 27, connectionstyle="arc3,rad=-0.25")           # gate -> moe (routing weights)
    arrow(71.5, 30, 71.5, 27)                                         # global attn -> moe (values)
    arrow(63, 22.5, 57, 16.5, connectionstyle="arc3,rad=0.25")        # moe -> fusion

    box(99, 25, 19, 10, "Fused feature\n-> Linear head\nEq. (11)-(12)", fc="#fdeaea", ec="#a33")
    arrow(57, 16.5, 99, 27, connectionstyle="arc3,rad=-0.15")

    ax.text(2, 42, "Hybrid model only:\nSwin-T stages 0-2\nreplace Patch Embed\n+ early blocks\n(feature map\n14x14x384)", fontsize=7.4,
           bbox=dict(boxstyle="round", fc="#f5f5f5", ec="#999"))
    ax.text(66, -3, "Solid arrows = data flow. The Monitor-Gated Global Attention output feeds BOTH the SwiGLU\n"
                    "gate (routing weights) and the MoE experts (token values); Local Window Attention also\n"
                    "skips directly into the Fusion layer alongside the MoE output.",
           ha="center", fontsize=7.3, color="#555")
    fig.tight_layout()
    fig.savefig(f"{F}/fig2_architecture.png", dpi=220)
    plt.close(fig)
    print("saved fig2_architecture.png")


# ---------------------------------------------------------------- Fig 3: training curves
def fig_curves():
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.6))
    for a in ARCHS:
        d = json.load(open(f"{R}/alzheimer_oasis_{a}_results.json"))
        h = d["history"]; ep = [x["epoch"] for x in h]
        ax[0].plot(ep, [x["train_loss"] for x in h], "-o", ms=3, color=COLORS[a], label=LABELS[a])
        ax[1].plot(ep, [x["val_f1_macro"] for x in h], "-o", ms=3, color=COLORS[a], label=LABELS[a])
        ax[2].plot(ep, [x["val_auc_macro"] for x in h], "-o", ms=3, color=COLORS[a], label=LABELS[a])
    for a, t in zip(ax, ["Training loss", "Validation macro F1", "Validation macro ROC-AUC"]):
        a.set_xlabel("epoch"); a.set_title(t); a.grid(alpha=.3)
    ax[0].set_ylabel("loss"); ax[1].set_ylabel("F1"); ax[2].set_ylabel("AUC")
    ax[1].set_ylim(0, 1); ax[2].set_ylim(0.4, 1.0)
    ax[2].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, borderaxespad=0)
    fig.suptitle("OASIS Alzheimer MRI-slice classification — training dynamics (all 9 models)")
    fig.tight_layout(rect=[0, 0, 0.86, 0.94])
    fig.savefig(f"{F}/fig3_training_curves.png", dpi=180)
    plt.close(fig)
    print("saved fig3_training_curves.png")


# ---------------------------------------------------------------- Fig 4: OASIS bar chart
def fig_bars():
    rows = []
    for a in ARCHS:
        d = json.load(open(f"{R}/alzheimer_oasis_{a}_results.json"))
        t = d["test_metrics"]
        rows.append((a, t["f1_macro"], t["roc_auc_macro"], t["accuracy"]))
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    x = np.arange(len(rows)); w = 0.27
    ax.bar(x - w, [r[3] for r in rows], w, label="Accuracy", color="#9fb8d8")
    ax.bar(x, [r[1] for r in rows], w, label="F1 (macro)", color="#4C72B0")
    ax.bar(x + w, [r[2] for r in rows], w, label="ROC-AUC (macro)", color="#c44e52")
    for i, r in enumerate(rows):
        ax.text(i - w, r[3] + .012, f"{r[3]:.3f}", ha="center", fontsize=7, rotation=90)
        ax.text(i, r[1] + .012, f"{r[1]:.3f}", ha="center", fontsize=7, rotation=90)
        ax.text(i + w, r[2] + .012, f"{r[2]:.3f}", ha="center", fontsize=7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([LABELS[r[0]] for r in rows], rotation=20, ha="right")
    ax.axvline(4.5, color="#999", ls="--", lw=1)
    ax.text(2, 1.12, "Transformer family", ha="center", fontsize=9, style="italic", color="#555")
    ax.text(7, 1.12, "CNN baselines", ha="center", fontsize=9, style="italic", color="#555")
    ax.set_ylim(0, 1.35); ax.grid(axis="y", alpha=.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.5)
    ax.set_title("OASIS Alzheimer MRI-slice classification — test-set performance (all 9 models)")
    fig.tight_layout(); fig.savefig(f"{F}/fig4_oasis_bars.png", dpi=180)
    plt.close(fig)
    print("saved fig4_oasis_bars.png")


# ---------------------------------------------------------------- Fig 5: confusion matrix (hybrid)
def fig_confmat(best="hybrid"):
    d = json.load(open(f"{R}/alzheimer_oasis_{best}_results.json"))
    cm = np.array(d["test_metrics"]["confusion_matrix"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right"); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    ax.set_title(f"Confusion matrix (row-normalised)\n{LABELS[best]}, OASIS test set", fontsize=11)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i,j]:.0f}\n({cmn[i,j]*100:.1f}%)", ha="center", va="center",
                    fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalised fraction")
    fig.tight_layout(); fig.savefig(f"{F}/fig5_confusion_matrix.png", dpi=180)
    plt.close(fig)
    print("saved fig5_confusion_matrix.png")


# ---------------------------------------------------------------- Fig 1: end-to-end pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11.5, 3.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 24); ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3fb", ec="#3a5a9a", fs=8.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.1",
                                    fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                     lw=1.2, color="#333"))

    steps = [
        ("OASIS MRI\nslices\n(4 classes)", "#f3f0e8", "#8a7a55"),
        ("Pre-processing:\nresize 224x224,\nnormalise, augment", "#eef3fb", "#3a5a9a"),
        ("Stratified\n70/15/15 split\n(class-weighted)", "#eef3fb", "#3a5a9a"),
        ("GH-MoE ViT /\nHybrid\n(Fig. 2)", "#fdf2e3", "#b5772e"),
        ("Softmax\nprobabilities\n(4-way)", "#eef7ee", "#4a824a"),
        ("Diagnosis +\nGrad-CAM\nexplanation", "#fdeaea", "#a33"),
    ]
    w, gap = 14, 2.2
    x = 1
    for i, (t, fc, ec) in enumerate(steps):
        box(x, 6, w, 12, t, fc, ec)
        if i < len(steps) - 1:
            arrow(x + w, 12, x + w + gap, 12)
        x += w + gap
    fig.tight_layout()
    fig.savefig(f"{F}/fig1_pipeline.png", dpi=220)
    plt.close(fig)
    print("saved fig1_pipeline.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_architecture()
    fig_curves()
    fig_bars()
    fig_confmat("hybrid")
