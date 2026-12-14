# -*- coding: utf-8 -*-
"""Why do some models' Grad-CAM maps correlate with those of their randomised versions?
For each model (fold-0 checkpoint, the same 120 test slices as src/xai_cv.py):
  rho(trained, random seed 0), rho(random seed 0, random seed 1)  -- an architecture prior shared by random nets
  rho(map, image intensity) for the trained and the random model    -- maps that follow the input image
  rho(map, window-boundary pattern)                                  -- 7x7-token window partition seams
Output: results_cv/xai_sanity_diag.json"""
import os, sys, json
import numpy as np
import torch
from PIL import Image
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from data_cv import cohort_subjects, fold_split
from backbones import build_arch
from gradcam_any import gradcam
from train_cv import EXPS
from xai_cv import TF, PER_CLASS, randomise
import torch.nn as nn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHS = ["hybrid", "swin_dense", "ghmoe", "ghmoe_conv", "swin", "resnet"]


def randomise_seed(model, seed):
    torch.manual_seed(seed)
    for m in model.modules():
        if hasattr(m, "reset_parameters") and m is not model:
            m.reset_parameters()
    for n, p in model.named_parameters():
        if p.dim() >= 2 and not any(n.endswith(s) for s in ("weight", "bias")):
            nn.init.trunc_normal_(p, std=0.02)
    return model


def rho(a, b):
    v = [stats.spearmanr(x.ravel(), y.ravel())[0] for x, y in zip(a, b) if x.std() > 0 and y.std() > 0]
    return float(np.mean(v)) if v else float("nan")


def cams(model, tgt, X, Y, dev, moe):
    return np.concatenate([gradcam(model, tgt, X[i:i + 12], Y[i:i + 12], dev, moe)[0] for i in range(0, len(X), 12)])


def main():
    dev = torch.device("cuda")
    subj, files, lab = cohort_subjects(*EXPS["t88m_age60"])
    _, _, te = fold_split(subj, lab, 0)
    rng = np.random.default_rng(0); sel = []
    for k in range(3):
        cand = [(p, lab[s]) for s in te if lab[s] == k for p in files[s]]
        sel += [cand[i] for i in rng.choice(len(cand), min(PER_CLASS, len(cand)), replace=False)]
    X = torch.stack([TF(Image.open(p).convert("RGB")) for p, _ in sel]); Y = torch.tensor([y for _, y in sel])
    img = (X[:, 0].numpy() + 1) / 2
    g = np.zeros((224, 224)); step = 224 / 14 * 7                       # 7x7-token windows on the 14x14 grid
    for c in np.arange(step, 224, step):
        g[:, int(c) - 4:int(c) + 4] = 1; g[int(c) - 4:int(c) + 4, :] = 1
    seams = np.repeat(g[None], len(X), 0)
    out = {}
    for a in ARCHS:
        model, moe, tgt = build_arch(a, 3)
        ck = torch.load(os.path.join(HERE, "results_cv", "t88m_age60", f"{a}_f0_best.pt"), map_location="cpu")
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck.items()}); model.to(dev)
        ct = cams(model, tgt, X, Y, dev, moe)
        r0 = cams(randomise_seed(model, 0).to(dev), tgt, X, Y, dev, moe)
        r1 = cams(randomise_seed(model, 1).to(dev), tgt, X, Y, dev, moe)
        out[a] = {"trained_vs_rand0": rho(ct, r0), "rand0_vs_rand1": rho(r0, r1), "trained_vs_image": rho(ct, img),
                  "rand_vs_image": rho(r0, img), "trained_vs_seams": rho(ct, seams), "rand_vs_seams": rho(r0, seams)}
        print(a, {k: round(v, 2) for k, v in out[a].items()}, flush=True)
        del model; torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(HERE, "results_cv", "xai_sanity_diag.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
