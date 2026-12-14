# -*- coding: utf-8 -*-
"""Fig. 8 (round 5): full-width attribution examples for the Hybrid, Swin-T and ResNet-50 on six fold-0 test slices
(two per class, z = 52 and 84): input with proxy regions, Grad-CAM at the early layer, IG (mid-grey baseline, 64
steps) and IG (black baseline, 64 steps); true-class logit as target. Output: figures/r5_fig_xai.png"""
import os, sys
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from data_cv import CLASSES
from gradcam_any import gradcam
from xai_cv import TF, regions
from xai_r5 import load, ig, sample, EARLY

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sel, _ = sample("t88m_age60")
    pick = []
    for k in range(3):
        cand = [it for it in sel if it[1] == k and int(os.path.basename(it[0])[-7:-4]) in (52, 84)]
        pick += cand[:2]
    X = torch.stack([TF(Image.open(p).convert("RGB")) for p, _ in pick]); Y = torch.tensor([y for _, y in pick])
    md, sd = os.path.join(HERE, "data/oasis_t88/masked"), os.path.join(HERE, "data/oasis_t88/fseg")
    R = [regions(os.path.join(md, os.path.basename(p)), os.path.join(sd, os.path.basename(p)), int(os.path.basename(p)[-7:-4]))
         for p, _ in pick]
    archs = ["hybrid", "swin", "resnet"]; names = {"hybrid": "Hybrid", "swin": "Swin-T", "resnet": "ResNet-50"}
    maps = {}
    for a in archs:
        model, moe, _ = load("t88m_age60", a, dev)
        gc = gradcam(model, EARLY[a], X, Y, dev, moe)[0]
        g64 = ig(model, X, Y, dev, moe, 64, torch.zeros(1, 3, 224, 224))[0]
        b64 = ig(model, X, Y, dev, moe, 64, -torch.ones(1, 3, 224, 224))[0]
        maps[a] = (gc, g64, b64); del model; torch.cuda.empty_cache()
    nrow = 1 + 3 * len(archs)
    fig, ax = plt.subplots(nrow, len(pick), figsize=(13, 2.15 * nrow))
    for j in range(len(pick)):
        g = X[j, 0].numpy() * 0.5 + 0.5
        ax[0, j].imshow(g, cmap="gray"); ax[0, j].contour(R[j]["vent"], [0.5], colors="magenta", linewidths=0.8)
        if R[j]["mtl"].any():
            ax[0, j].contour(R[j]["mtl"], [0.5], colors="lime", linewidths=0.8)
        ax[0, j].set_title(f"{CLASSES[pick[j][1]].replace('CDR1+', 'CDR ≥ 1').replace('CDR0.5', 'CDR 0.5').replace('CDR0', 'CDR 0')}, "
                           f"z = {os.path.basename(pick[j][0])[-7:-4]}", fontsize=11)
        for r_, a in enumerate(archs):
            for q, lab in enumerate(("Grad-CAM, early layer", "IG, mid-grey baseline", "IG, black baseline")):
                axx = ax[1 + 3 * r_ + q, j]; axx.imshow(g, cmap="gray")
                m = maps[a][q][j]; m = m / (np.percentile(m, 99.5) + 1e-12)
                axx.imshow(np.clip(m, 0, 1), cmap="jet", alpha=0.45)
                if j == 0:
                    axx.set_ylabel(f"{names[a]}\n{lab}", fontsize=10)
    for axx in ax.ravel():
        axx.set_xticks([]); axx.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figures", "r5_fig_xai.png"), dpi=170); plt.close(fig)


if __name__ == "__main__":
    main()
