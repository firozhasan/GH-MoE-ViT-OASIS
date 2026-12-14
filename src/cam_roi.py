# -*- coding: utf-8 -*-
"""Quantitative Grad-CAM localisation on OASIS (revision, reviewer Q3).

The Kaggle/OASIS slice release has no anatomical segmentations, so hippocampal masks are not
available. We therefore derive three image-based regions per slice (non-skull-stripped axial
T1 slices) and measure how Grad-CAM energy distributes over them:
  * HEAD       : thresholded, hole-filled largest foreground component
  * BRAIN      : HEAD eroded by 10 px (removes scalp / skull ring)   -> intracranial proxy
  * NON-BRAIN  : background + scalp/skull ring  (energy here = shortcut indicator)
  * VENT       : dark (CSF-intensity) pixels within the central 40 % radius of BRAIN, dilated 4 px
                 -> ventricular / peri-ventricular proxy (ventricular enlargement is an AD marker)
Metrics per model (seed-0 checkpoint, class-stratified test slices):
  energy fraction in each region, enrichment = energy fraction / area fraction (1 = no preference),
  and pointing game (CAM argmax inside BRAIN).
CAM maps are produced by src/gradcam_any.py: the gradient-weighted token map at the target layer
is reshaped to its g x g grid (14 x 14 for the transformer models) and bilinearly upsampled
(align_corners=False) to 224 x 224 before normalisation to [0, 1]."""
import os, sys, json
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from data_subject import build_subject_split
from backbones import build_arch
from gradcam_any import gradcam
import torchvision.transforms as T

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RD = os.path.join(HERE, "results_subject"); FD = os.path.join(HERE, "figures")
ARCHS = ["hybrid", "vit", "swin", "maxvit", "resnet", "efficientnet", "densenet", "simplecnn", "ghmoe", "ghmoe_conv"]
PER_CLASS = 60


def masks(gray):
    head = gray > 35
    head = ndi.binary_fill_holes(ndi.binary_closing(head, iterations=3))
    lab, n = ndi.label(head)
    if n > 1:
        head = lab == (np.argmax(ndi.sum(head, lab, range(1, n + 1))) + 1)
    brain = ndi.binary_erosion(head, iterations=12)
    if brain.sum() < 500:
        brain = ndi.binary_erosion(head, iterations=4)
    cy, cx = ndi.center_of_mass(brain)
    r_eq = np.sqrt(brain.sum() / np.pi)
    yy, xx = np.mgrid[:gray.shape[0], :gray.shape[1]]
    central = ((yy - cy) ** 2 + (xx - cx) ** 2) < (0.40 * r_eq) ** 2
    thr = 0.45 * np.median(gray[brain]) if brain.any() else 0
    vent = ndi.binary_dilation(brain & central & (gray < thr), iterations=4) & brain
    return {"brain": brain, "nonbrain": ~brain, "vent": vent, "head": head}


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes, items, _ = build_subject_split(os.path.join(HERE, "data/oasis"), seed=0)
    rng = np.random.default_rng(0)
    sel = []
    for ci in range(len(classes)):
        cand = [it for it in items["test"] if it[1] == ci]
        sel += [cand[i] for i in rng.choice(len(cand), min(PER_CLASS, len(cand)), replace=False)]
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    X = torch.stack([tf(Image.open(p).convert("RGB")) for p, _ in sel]); Y = torch.tensor([y for _, y in sel])
    G = [np.asarray(Image.open(p).convert("L").resize((224, 224))).astype(float) for p, _ in sel]
    MK = [masks(g) for g in G]
    out = {"n_slices": len(sel), "per_class": PER_CLASS, "models": {}}
    example = {}
    for a in ARCHS:
        ck = os.path.join(RD, f"oasis_{a}_s0_best.pt")
        if not os.path.exists(ck):
            continue
        model, is_moe, tgt = build_arch(a, len(classes), 224)
        if a == "vit":            # timm ViT classifies from CLS only: patch tokens after the final norm get
            tgt = "blocks.11.norm1"   # zero gradient, so use the last block's input (standard ViT Grad-CAM)
        model.load_state_dict(torch.load(ck, map_location="cpu")); model.to(dev)
        cams = []
        for i in range(0, len(X), 16):
            c, _ = gradcam(model, tgt, X[i:i + 16], Y[i:i + 16], dev, is_moe); cams.append(c)
        cams = np.concatenate(cams)
        E = {k: [] for k in ("brain", "nonbrain", "vent")}; ENR = {k: [] for k in E}; hit = []
        n_degenerate = 0
        for c, m in zip(cams, MK):
            if not np.isfinite(c).all() or c.max() <= 1e-6:      # all-zero CAM after ReLU: no localisation
                n_degenerate += 1; continue
            tot = c.sum() + 1e-8
            for k in E:
                ef = float((c * m[k]).sum() / tot); af = float(m[k].mean())
                E[k].append(ef); ENR[k].append(ef / max(af, 1e-6))
            iy, ix = np.unravel_index(np.argmax(c), c.shape); hit.append(bool(m["brain"][iy, ix]))
        out["models"][a] = {"energy_frac": {k: float(np.mean(v)) for k, v in E.items()},
                            "energy_frac_sd": {k: float(np.std(v)) for k, v in E.items()},
                            "enrichment": {k: float(np.mean(v)) for k, v in ENR.items()},
                            "pointing_game_brain": float(np.mean(hit)),
                            "n_degenerate": n_degenerate, "n_used": len(hit), "target_layer": tgt}
        if a == "hybrid":
            example = {"cams": cams[::PER_CLASS // 2][:8]}
        print(a, out["models"][a], flush=True)
        del model; torch.cuda.empty_cache()
    out["area_frac"] = {k: float(np.mean([m[k].mean() for m in MK])) for k in ("brain", "nonbrain", "vent")}
    json.dump(out, open(os.path.join(RD, "cam_roi.json"), "w"), indent=2)

    # figure: example masks + hybrid CAM, and per-model energy bars
    idx = list(range(0, len(sel), PER_CLASS // 2))[:8]
    fig = plt.figure(figsize=(14, 6.5))
    for j, i in enumerate(idx[:4]):
        ax = fig.add_subplot(2, 6, j + 1); ax.imshow(G[i], cmap="gray")
        ax.contour(MK[i]["brain"], [0.5], colors="lime", linewidths=0.8)
        ax.contour(MK[i]["vent"], [0.5], colors="magenta", linewidths=0.8)
        if example:
            ax.imshow(example["cams"][j * 2 if j * 2 < len(example["cams"]) else 0], cmap="jet", alpha=0.35)
        ax.set_title(f"{classes[sel[i][1]].replace('Demented', '')}", fontsize=8); ax.axis("off")
    ax = fig.add_subplot(2, 1, 2)
    names = list(out["models"]); x = np.arange(len(names))
    for k, (key, col) in enumerate((("brain", "#27ae60"), ("vent", "#8e44ad"), ("nonbrain", "#7f8c8d"))):
        ax.bar(x + (k - 1) * 0.27, [out["models"][n]["energy_frac"][key] for n in names], 0.27, color=col,
               label={"brain": "intracranial (BRAIN)", "vent": "central CSF / ventricular (VENT)",
                      "nonbrain": "skull + background"}[key])
    for key, col in (("brain", "#27ae60"), ("vent", "#8e44ad"), ("nonbrain", "#7f8c8d")):
        ax.axhline(out["area_frac"][key], color=col, ls="--", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30); ax.set_ylabel("fraction of Grad-CAM energy")
    ax.set_ylim(0, 0.78); ax.legend(fontsize=8, ncol=3, loc="upper center"); ax.set_title("Grad-CAM energy by region (dashed = area fraction, i.e. a uniform map)")
    fig.tight_layout(); fig.savefig(os.path.join(FD, "rev_fig8_cam_roi.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
