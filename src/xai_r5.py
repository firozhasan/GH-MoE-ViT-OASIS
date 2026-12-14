# -*- coding: utf-8 -*-
"""Round-5 explainability diagnostics (M9). Limited diagnostic on the fold-0 checkpoints only (no other fold kept
checkpoints); fold-0 test subjects: 40 (20 CDR 0, 14 CDR 0.5, 6 CDR >= 1).

Sampling (G2)  equal contribution per subject: three fixed band positions per test subject (z = 52, 64, 84; z = 52
               and 64 lie in the MTL-proxy range z <= 66) -> 120 slices from 40 unique subjects. The R3 sample (40
               random slices per class) is re-drawn only to count its unique subjects.
Target         the logit (pre-softmax) of the subject's true class, identical for trained and randomised networks.
Randomisation  5 seeds; every module with reset_parameters() is re-initialised (Linear, Conv, LayerNorm weights /
               biases, BatchNorm affine parameters *and* running statistics -> mean 0, var 1), free tensors
               (positional embeddings, monitor token) ~ N(0, 0.02^2) truncated; the network is then in eval mode.
IG (G3)        baseline A = all-zero tensor *after* normalisation = uniform mid-grey (intensity 0.5) image (the R3
               setting); baseline B = black image (intensity 0, the background value; normalised -1), for which
               background pixels have zero attribution by construction. Right Riemann sum with 16/32/64/128 steps;
               signed completeness residual |sum_i a_i - (F(x) - F(x'))| / |F(x) - F(x')| before taking |a|.
               Map = |a| summed over the 3 channels.
Regions        atlas-aligned proxy regions (src/xai_cv.py regions()): BRAIN = masked-image intensity > 0; central
               CSF = FAST label 1 inside 0.45 x equivalent radius of BRAIN around its centroid; MTL proxy = BRAIN
               inside two boxes (rows 90-140, columns 46-74 and 102-130 of the 208 x 176 slice) for z <= 66.
               Masks are padded to 208 x 208 and resized to 224 x 224 with nearest-neighbour interpolation.
Enrichment     per slice: (map mass in R / total map mass) / (area of R / image area); and a brain-referenced
               version (mass in R / mass in BRAIN) / (area R / area BRAIN); slices with an empty R are skipped for
               R; mean over slices.
Grad-CAM (G4)  final layer (R3 target) and an earlier layer that feeds both the monitor and the patch path
               (Hybrid: the 1x1 projection after Swin stage 3; GH-MoE+conv: the conv stem output); zero-map rate
               per class; methods compared on the common slices where every map is non-zero.
Occlusion      unmasked-image (t88u) fold-0 models: extracranial voxels set to 0 (background) versus an equal
               number of randomly chosen brain voxels set to 0 (5 draws); change in P(true class) and accuracy.
Output: results_r5/xai.json"""
import os, sys, json
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from data_cv import cohort_subjects, fold_split, CLASSES
from backbones import build_arch
from gradcam_any import gradcam
from xai_cv import TF, TF_MASK, regions

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHS = ["hybrid", "ghmoe_conv", "swin", "swin_dense", "resnet"]
EARLY = {"hybrid": "proj", "ghmoe_conv": "embed.proj", "swin_dense": "proj", "swin": "layers.1", "resnet": "layer3"}
ZS = (52, 64, 84)
STEPS = (16, 32, 64, 128)
N_RAND = 5
BS = 6


def load(exp, a, dev):
    model, moe, tgt = build_arch(a, 3)
    sd = torch.load(os.path.join(HERE, "results_cv", exp, f"{a}_f0_best.pt"), map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return model.to(dev).eval(), moe, tgt


def fwd(model, x, moe):
    return model(x, return_aux=False) if moe else model(x)


def randomise(model, seed):
    torch.manual_seed(seed)
    for m in model.modules():
        if hasattr(m, "reset_parameters") and m is not model:
            m.reset_parameters()
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats()
    for n, p in model.named_parameters():
        if p.dim() >= 2 and not any(n.endswith(s) for s in ("weight", "bias")):
            nn.init.trunc_normal_(p, std=0.02)
    return model.eval()


def ig(model, x, y, dev, moe, steps, base):
    x = x.to(dev); b = base.to(dev).expand_as(x); tot = torch.zeros_like(x)
    for a in torch.linspace(1 / steps, 1, steps):
        xi = (b + a * (x - b)).requires_grad_(True)
        g, = torch.autograd.grad(fwd(model, xi, moe).gather(1, y.to(dev).view(-1, 1)).sum(), xi); tot += g
    attr = (x - b) * tot / steps
    with torch.no_grad():
        fx = fwd(model, x, moe).gather(1, y.to(dev).view(-1, 1)).squeeze(1)
        fb = fwd(model, b, moe).gather(1, y.to(dev).view(-1, 1)).squeeze(1)
    resid = ((attr.sum((1, 2, 3)) - (fx - fb)).abs() / (fx - fb).abs().clamp_min(1e-6)).cpu().numpy()
    return attr.abs().sum(1).detach().cpu().numpy(), resid


def batched(fn, X, Y):
    outs = [fn(X[i:i + BS], Y[i:i + BS]) for i in range(0, len(X), BS)]
    return [np.concatenate([o[k] for o in outs]) for k in range(len(outs[0]))]


def enrich(maps, R, valid=None):
    out = {}
    for k in ("brain", "vent", "mtl", "out"):
        e, eb = [], []
        for i, (c, m) in enumerate(zip(maps, R)):
            if (valid is not None and not valid[i]) or not m[k].any() or c.sum() <= 1e-12:
                continue
            e.append((c * m[k]).sum() / c.sum() / m[k].mean())
            if k not in ("brain", "out") and (c * m["brain"]).sum() > 0:
                eb.append((c * m[k]).sum() / (c * m["brain"]).sum() / (m[k].sum() / m["brain"].sum()))
        out[k] = {"enrichment": float(np.mean(e)) if e else None, "n": len(e),
                  "enrichment_brain_ref": float(np.mean(eb)) if eb else None}
    out["out_mass_frac"] = float(np.mean([(c * m["out"]).sum() / c.sum() for c, m in zip(maps, R) if c.sum() > 1e-12]))
    return out


def rho(a, b):
    v = [stats.spearmanr(x.ravel(), y.ravel())[0] for x, y in zip(a, b) if x.std() > 0 and y.std() > 0]
    return float(np.mean(v)) if v else float("nan")


def sample(exp):
    subj, files, lab = cohort_subjects("t88m" if exp == "t88m_age60" else "t88u", "age60")
    _, _, te = fold_split(subj, lab, 0)
    sel = [(p, lab[s]) for s in te for p in files[s] if int(os.path.basename(p)[-7:-4]) in ZS]
    rng = np.random.default_rng(0); old = []                      # R3 sample, only to count unique subjects
    for k in range(3):
        cand = [(p, lab[s]) for s in te if lab[s] == k for p in files[s]]
        old += [cand[i] for i in rng.choice(len(cand), min(40, len(cand)), replace=False)]
    uniq = lambda L: len({os.path.basename(p)[:9] for p, _ in L})
    per_subj_old = np.bincount(np.unique([os.path.basename(p)[:9] for p, _ in old], return_inverse=True)[1])
    return sel, {"r5_n_slices": len(sel), "r5_unique_subjects": uniq(sel),
                 "r3_n_slices": len(old), "r3_unique_subjects": uniq(old),
                 "r3_slices_per_subject_range": [int(per_subj_old.min()), int(per_subj_old.max())]}


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"settings": {"z": ZS, "steps": STEPS, "n_randomisations": N_RAND, "target": "true-class logit"}}
    sel, out["sampling"] = sample("t88m_age60")
    X = torch.stack([TF(Image.open(p).convert("RGB")) for p, _ in sel]); Y = torch.tensor([y for _, y in sel])
    md, sd = os.path.join(HERE, "data/oasis_t88/masked"), os.path.join(HERE, "data/oasis_t88/fseg")
    R = [regions(os.path.join(md, os.path.basename(p)), os.path.join(sd, os.path.basename(p)), int(os.path.basename(p)[-7:-4]))
         for p, _ in sel]
    out["area_frac"] = {k: float(np.mean([r[k].mean() for r in R if r[k].any()])) for k in ("brain", "vent", "mtl", "out")}
    base_grey = torch.zeros(1, 3, 224, 224); base_black = -torch.ones(1, 3, 224, 224)
    out["models"] = {}
    for a in ARCHS:
        model, moe, tgt = load("t88m_age60", a, dev); r = {}
        gc_f = batched(lambda x, y: gradcam(model, tgt, x, y, dev, moe), X, Y)[0]
        gc_e = batched(lambda x, y: gradcam(model, EARLY[a], x, y, dev, moe), X, Y)[0]
        nz = lambda M: np.array([np.isfinite(c).all() and c.max() > 1e-8 for c in M])
        r["gradcam_zero_rate_by_class"] = {"final": {CLASSES[k]: float(1 - nz(gc_f)[Y.numpy() == k].mean()) for k in range(3)},
                                           "early": {CLASSES[k]: float(1 - nz(gc_e)[Y.numpy() == k].mean()) for k in range(3)}}
        r["target_layers"] = {"final": tgt, "early": EARLY[a]}
        conv = {}
        for s in STEPS:
            m_, res = batched(lambda x, y: ig(model, x, y, dev, moe, s, base_grey), X, Y)
            conv[s] = {"median_rel_residual": float(np.median(res)), "p90_rel_residual": float(np.percentile(res, 90))}
            if s == 32: ig32 = m_
            if s == 128: ig128 = m_
        r["ig_convergence_grey"] = conv
        igb, resb = batched(lambda x, y: ig(model, x, y, dev, moe, 128, base_black), X, Y)
        r["ig_black_128_residual_median"] = float(np.median(resb))
        common = nz(gc_f) & nz(gc_e)
        r["n_common_valid"] = int(common.sum())
        r["enrichment"] = {"gradcam_final_all": enrich(gc_f, R), "gradcam_final_common": enrich(gc_f, R, common),
                           "gradcam_early_common": enrich(gc_e, R, common), "ig_grey32_common": enrich(ig32, R, common),
                           "ig_grey128_common": enrich(ig128, R, common), "ig_black128_common": enrich(igb, R, common)}
        r["rho_ig32_vs_ig128"] = rho(ig32, ig128); r["rho_ig_grey_vs_black"] = rho(ig128, igb)
        # randomisation, 5 seeds, fixed true-class target
        rr = {"gradcam_final": [], "gradcam_early": [], "ig_grey64": []}
        ig64 = batched(lambda x, y: ig(model, x, y, dev, moe, 64, base_grey), X, Y)[0]
        state = {k: v.clone() for k, v in model.state_dict().items()}
        for sd_ in range(N_RAND):
            rnd = randomise(model, sd_)
            rr["gradcam_final"].append(rho(gc_f, batched(lambda x, y: gradcam(rnd, tgt, x, y, dev, moe), X, Y)[0]))
            rr["gradcam_early"].append(rho(gc_e, batched(lambda x, y: gradcam(rnd, EARLY[a], x, y, dev, moe), X, Y)[0]))
            rr["ig_grey64"].append(rho(ig64, batched(lambda x, y: ig(rnd, x, y, dev, moe, 64, base_grey), X, Y)[0]))
            model.load_state_dict(state)
        r["randomisation_spearman"] = {k: {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)),
                                           "values": v} for k, v in rr.items()}
        out["models"][a] = r; print(a, json.dumps(r)[:1500], flush=True)
        del model; torch.cuda.empty_cache()
    # occlusion on unmasked-image models
    ud = os.path.join(HERE, "data/oasis_t88/unmasked")
    XU = torch.stack([TF(Image.open(os.path.join(ud, os.path.basename(p))).convert("RGB")) for p, _ in sel])
    brain = torch.tensor(np.stack([r_["brain"] for r_ in R]))[:, None].expand(-1, 3, -1, -1)
    extra = (~brain) & (XU > -0.99)                                   # non-background extracranial voxels
    occ = {}
    for a in ("hybrid", "ghmoe_conv", "swin", "resnet"):
        model, moe, _ = load("t88u_age60", a, dev)
        def prob(Xi):
            with torch.no_grad():
                return np.concatenate([torch.softmax(fwd(model, Xi[i:i + 24].to(dev), moe).float(), 1).cpu().numpy()
                                       for i in range(0, len(Xi), 24)])
        p0 = prob(XU); Xe = XU.clone(); Xe[extra] = -1.0; pe = prob(Xe)
        rng = np.random.default_rng(0); dr = []; ar = []
        for _ in range(5):
            Xr = XU.clone()
            for i in range(len(XU)):
                n = int(extra[i, 0].sum()); bi = np.flatnonzero(brain[i, 0].numpy().ravel())
                k = rng.choice(bi, min(n, len(bi)), replace=False)
                Xr[i].view(3, -1)[:, k] = -1.0
            pr = prob(Xr); dr.append(float((pr[np.arange(len(Y)), Y] - p0[np.arange(len(Y)), Y]).mean()))
            ar.append(float((pr.argmax(1) == Y.numpy()).mean()))
        yi = np.arange(len(Y))
        occ[a] = {"acc_original": float((p0.argmax(1) == Y.numpy()).mean()),
                  "acc_extracranial_removed": float((pe.argmax(1) == Y.numpy()).mean()),
                  "acc_random_brain_occluded": ar,
                  "dP_true_extracranial": float((pe[yi, Y] - p0[yi, Y]).mean()),
                  "dP_true_random_brain": dr,
                  "pred_change_rate_extracranial": float((pe.argmax(1) != p0.argmax(1)).mean()),
                  "mean_extracranial_voxel_frac": float(extra[:, 0].float().mean())}
        print("occlusion", a, occ[a], flush=True)
        del model; torch.cuda.empty_cache()
    out["occlusion_t88u"] = occ
    json.dump(out, open(os.path.join(HERE, "results_r5", "xai.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
