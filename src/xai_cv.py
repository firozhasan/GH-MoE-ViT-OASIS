# -*- coding: utf-8 -*-
"""Explainability analysis on the official T88 data (fold-0 checkpoints of results_cv/<exp>/).

Attribution methods
  Grad-CAM            src/gradcam_any.py (same target layers as before)
  Integrated Gradients (Sundararajan et al., 2017) w.r.t. the input, zero (mid-grey) baseline, 32 steps,
                       |attribution| summed over channels
Sanity check (Adebayo et al., 2018): model-parameter randomisation -- every layer re-initialised -- and the
Spearman rank correlation between each map and the map of the randomised model (a faithful method should give a
low correlation).
Regions, exact for these images (all in the atlas grid, transformed exactly like the network input):
  BRAIN  = brain mask of the skull-stripped image (intensity > 0)
  VENT   = FAST CSF label within the central 45 % radius of BRAIN  (ventricular CSF)
  MTL    = BRAIN inside two fixed atlas-space boxes lateral to the midbrain on slices z <= 66
           (rows 90-140, |col - 88| in 14..42 of the 208 x 176 slice) -- an approximate hippocampal /
           parahippocampal region, not a segmentation
  OUT    = everything outside BRAIN (background for t88m; skull, scalp and background for t88u)
Also diagnoses all-zero Grad-CAM maps: for the GH-MoE models the head is linear in [monitor ; mean token], so the
Grad-CAM weight is identical for every token and the map is ReLU(token . w); it is identically zero exactly when
every token's contribution through the mean-token branch to the target logit is <= 0.
Output: results_cv/xai_<exp>.json, figures/cv_fig_xai_<exp>.png"""
import os, sys, json
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy import ndimage as ndi, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from data_cv import cohort_subjects, fold_split, PadSquare, CLASSES
from backbones import build_arch
from gradcam_any import gradcam
from train_cv import EXPS
import torchvision.transforms as T

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RD = os.path.join(HERE, "results_cv"); FD = os.path.join(HERE, "figures")
ARCHS = ["hybrid", "ghmoe_conv", "ghmoe", "swin", "swin_dense", "vit", "vit_tiny_conv", "resnet", "simplecnn"]
PER_CLASS = 40
IG_STEPS = 32
TF = T.Compose([PadSquare(), T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
TF_MASK = T.Compose([PadSquare(), T.Resize((224, 224), interpolation=T.InterpolationMode.NEAREST)])


def regions(path_m, path_seg, z):
    brain = np.asarray(TF_MASK(Image.open(path_m).convert("L"))) > 0
    seg = np.asarray(TF_MASK(Image.open(path_seg)))
    cy, cx = ndi.center_of_mass(brain); r = np.sqrt(brain.sum() / np.pi)
    yy, xx = np.mgrid[:224, :224]
    vent = (seg == 1) & brain & (((yy - cy) ** 2 + (xx - cx) ** 2) < (0.45 * r) ** 2)
    box = np.zeros((208, 208), bool)                 # slice is 208 x 176, padded to 208 x 208 (16 px each side)
    if z <= 66:
        c = 88 + 16
        box[90:141, c - 42:c - 13] = True; box[90:141, c + 14:c + 43] = True
    mtl = np.asarray(Image.fromarray(box).resize((224, 224), Image.NEAREST)) & brain
    return {"brain": brain, "vent": vent, "mtl": mtl, "out": ~brain}


def integrated_gradients(model, x, y, device, is_moe, steps=IG_STEPS):
    model.eval(); x = x.to(device); base = torch.zeros_like(x); tot = torch.zeros_like(x)
    for a in torch.linspace(1 / steps, 1, steps):
        xi = (base + a * (x - base)).requires_grad_(True)
        out = model(xi, return_aux=False) if is_moe else model(xi)
        g, = torch.autograd.grad(out.gather(1, y.to(device).view(-1, 1)).sum(), xi)
        tot += g
    ig = ((x - base) * tot / steps).abs().sum(1)
    return ig.detach().cpu().numpy()


def randomise(model):
    torch.manual_seed(0)
    for m in model.modules():
        if hasattr(m, "reset_parameters") and m is not model:
            m.reset_parameters()
    for n, p in model.named_parameters():            # free tensors (positional embeddings, monitor tokens, ...)
        if p.dim() >= 2 and not any(n.endswith(s) for s in ("weight", "bias")):
            nn.init.trunc_normal_(p, std=0.02)
    return model


def zero_map_diagnosis(model, x, y, device):
    """GH-MoE head: logit_c = w_c . [m ; mean_n t_n] + b. Returns per slice: is the token branch's contribution
    of every token to the target logit <= 0, and the monitor- and token-branch contributions."""
    model.eval()
    with torch.no_grad():
        out = model(x.to(device), return_aux=False)
        t = model._last_tokens                                      # B,N,D after the final norm
        Wh, Wo = model.head_fuse.weight, model.head.weight          # D x 2D,  C x D
        W = Wo @ Wh                                                 # C x 2D
        D = t.size(-1); wc = W[y.to(device)]                        # B x 2D
        tok = (t * wc[:, None, D:]).sum(-1)                         # per-token contribution (before 1/N)
        return {"all_tokens_nonpositive": (tok.max(1).values <= 0).cpu().numpy(),
                "token_branch": tok.mean(1).cpu().numpy()}


def energy(maps, R):
    res = {k: [] for k in ("brain", "vent", "mtl", "out")}; enr = {k: [] for k in res}; hit = []; n0 = 0
    for c, m in zip(maps, R):
        if not np.isfinite(c).all() or c.max() <= 1e-8:
            n0 += 1; continue
        tot = c.sum()
        for k in res:
            if m[k].any():
                ef = float((c * m[k]).sum() / tot); res[k].append(ef); enr[k].append(ef / m[k].mean())
        iy, ix = np.unravel_index(np.argmax(c), c.shape); hit.append(bool(m["brain"][iy, ix]))
    return {"energy_frac": {k: float(np.mean(v)) for k, v in res.items()},
            "enrichment": {k: float(np.mean(v)) for k, v in enr.items()},
            "pointing_game_brain": float(np.mean(hit)), "n_zero_maps": n0, "n_used": len(hit)}


def rank_corr(a, b):
    return float(np.nanmean([stats.spearmanr(x.ravel(), y.ravel())[0] if x.std() > 0 and y.std() > 0 else np.nan
                             for x, y in zip(a, b)]))


def main(exp="t88m_age60"):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subj, files, lab = cohort_subjects(*EXPS[exp])
    _, _, te = fold_split(subj, lab, 0)
    rng = np.random.default_rng(0); sel = []
    for k in range(3):
        cand = [(p, lab[s]) for s in te if lab[s] == k for p in files[s]]
        sel += [cand[i] for i in rng.choice(len(cand), min(PER_CLASS, len(cand)), replace=False)]
    X = torch.stack([TF(Image.open(p).convert("RGB")) for p, _ in sel]); Y = torch.tensor([y for _, y in sel])
    seg_dir = os.path.join(HERE, "data", "oasis_t88", "fseg"); m_dir = os.path.join(HERE, "data", "oasis_t88", "masked")
    R = [regions(os.path.join(m_dir, os.path.basename(p)), os.path.join(seg_dir, os.path.basename(p)),
                 int(os.path.basename(p)[-7:-4])) for p, _ in sel]
    out = {"exp": exp, "n_slices": len(sel), "per_class": PER_CLASS,
           "area_frac": {k: float(np.mean([r[k].mean() for r in R if r[k].any()])) for k in ("brain", "vent", "mtl", "out")},
           "models": {}}
    examples = {}
    for a in ARCHS:
        ck = os.path.join(RD, exp, f"{a}_f0_best.pt")
        if not os.path.exists(ck):
            continue
        model, is_moe, tgt = build_arch(a, 3)
        if a == "vit":
            tgt = "blocks.11.norm1"
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(ck, map_location="cpu").items()})
        model.to(dev)
        gc, ig, pred = [], [], []
        for i in range(0, len(X), 12):
            c, pr = gradcam(model, tgt, X[i:i + 12], Y[i:i + 12], dev, is_moe); gc.append(c); pred.append(pr)
            ig.append(integrated_gradients(model, X[i:i + 12], Y[i:i + 12], dev, is_moe))
        gc, ig, pred = np.concatenate(gc), np.concatenate(ig), np.concatenate(pred)
        res = {"gradcam": energy(gc, R), "ig": energy(ig, R), "accuracy_on_sample": float((pred == Y.numpy()).mean())}
        if hasattr(model, "head_fuse") and hasattr(model, "monitor") or a in ("ghmoe", "ghmoe_conv"):
            diag = [zero_map_diagnosis(model, X[i:i + 12], Y[i:i + 12], dev) for i in range(0, len(X), 12)]
            allneg = np.concatenate([d["all_tokens_nonpositive"] for d in diag])
            zero = np.array([not (np.isfinite(c).all() and c.max() > 1e-8) for c in gc])
            res["zero_map_diagnosis"] = {"n_zero": int(zero.sum()), "n_all_tokens_nonpositive": int(allneg.sum()),
                                         "agreement": float((zero == allneg).mean())}
        rnd = randomise(model).to(dev)
        gr, ir = [], []
        for i in range(0, len(X), 12):
            gr.append(gradcam(rnd, tgt, X[i:i + 12], Y[i:i + 12], dev, is_moe)[0])
            ir.append(integrated_gradients(rnd, X[i:i + 12], Y[i:i + 12], dev, is_moe))
        res["randomisation_spearman"] = {"gradcam": rank_corr(gc, np.concatenate(gr)), "ig": rank_corr(ig, np.concatenate(ir))}
        out["models"][a] = res
        examples[a] = (gc[::PER_CLASS // 2][:6], ig[::PER_CLASS // 2][:6])
        print(a, json.dumps(res), flush=True)
        del model, rnd; torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(RD, f"xai_{exp}.json"), "w"), indent=2)

    shown = [a for a in ("hybrid", "ghmoe_conv", "swin", "resnet") if a in examples]
    idx = list(range(0, len(sel), PER_CLASS // 2))[:6]
    fig, ax = plt.subplots(1 + 2 * len(shown), 6, figsize=(12, 2.1 * (1 + 2 * len(shown))))
    for j, i in enumerate(idx):
        g = (X[i, 0].numpy() * 0.5 + 0.5)
        ax[0, j].imshow(g, cmap="gray"); ax[0, j].contour(R[i]["vent"], [0.5], colors="magenta", linewidths=0.6)
        if R[i]["mtl"].any():
            ax[0, j].contour(R[i]["mtl"], [0.5], colors="lime", linewidths=0.6)
        ax[0, j].set_title(CLASSES[sel[i][1]] + f", z={os.path.basename(sel[i][0])[-7:-4]}", fontsize=7)
        for r, a in enumerate(shown):
            for q, (name, M) in enumerate((("Grad-CAM", examples[a][0]), ("IG", examples[a][1]))):
                axx = ax[1 + 2 * r + q, j]; axx.imshow(g, cmap="gray")
                m = M[j] / (M[j].max() + 1e-12); axx.imshow(m, cmap="jet", alpha=0.45)
                if j == 0:
                    axx.set_ylabel(f"{a}\n{name}", fontsize=7)
    for axx in ax.ravel():
        axx.set_xticks([]); axx.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(FD, f"cv_fig_xai_{exp}.png"), dpi=170); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "t88m_age60")
