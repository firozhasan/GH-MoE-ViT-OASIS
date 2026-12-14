# -*- coding: utf-8 -*-
"""Round-5 routing audit (M10) on the fold-0 checkpoints of the primary experiment (CPU only).
  1. normalisation audit: the auxiliary loss in model.MoE uses token-normalised usage f_k = (1/N) sum 1[k in Top-2]
     (sums to 2 over experts, uniform 0.5, max 1.0); RouteRecorder reports assignment-normalised usage
     u_k = f_k / 2 (uniform 0.25, max 0.5). Both are recomputed here from the router probabilities, and the loss
     value under perfectly uniform routing is evaluated.
  2. beyond class means: top-1 vs top-2 weight mass, router entropy, spatial usage per token position, per-subject
     usage variation and expert-pair frequencies, all on the fold-0 test subjects.
Output: results_r5/routing.json, figures/r5_routing_spatial.png"""
import os, sys, json, itertools
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from data_cv import build_cv_loaders, SUBJ_RE, CLASSES
from backbones import build_arch
from model import MoE

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = {"hybrid": "results_cv/t88m_age60/hybrid_f0_best.pt", "ghmoe_conv": "results_cv/t88m_age60/ghmoe_conv_f0_best.pt"}
PAIRS = list(itertools.combinations(range(4), 2))


def collect(arch):
    model, _, _ = build_arch(arch, 3)
    sd = torch.load(os.path.join(HERE, CK[arch]), map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()}); model.eval()
    moes = [m for m in model.modules() if isinstance(m, MoE)]
    store = {i: [] for i in range(len(moes))}
    hooks = [m.gate.register_forward_hook(lambda mod, inp, out, i=i: store[i].append(out.softmax(-1).detach()))
             for i, m in enumerate(moes)]
    auxes = []
    D = build_cv_loaders("t88m", "age60", fold=0, batch=24)
    Y = []
    with torch.no_grad():
        for x, y in D["test"]:
            _, aux = model(x); auxes.append(float(aux)); Y.append(y.numpy())
    for h in hooks:
        h.remove()
    subj = np.array([SUBJ_RE.search(os.path.basename(p)).group(1) for p, _ in D["items"]["test"]])
    P = {i: torch.cat(v).numpy() for i, v in store.items()}          # L x (n_img, N_tok, E)
    return P, np.concatenate(Y), subj, float(np.mean(auxes))


def analyse(arch):
    P, y, subj, aux_mean = collect(arch)
    E = 4; out = {"aux_loss_mean_test": aux_mean, "blocks": []}
    for li, p in P.items():
        n_img, N, _ = p.shape
        top = np.argsort(-p, -1)[..., :2]                             # n_img, N, 2
        w = np.take_along_axis(p, top, -1); w = w / w.sum(-1, keepdims=True)
        hard = np.zeros_like(p); np.put_along_axis(hard, top, 1.0, -1)
        f_tok = hard.mean((0, 1))                                      # token-normalised (loss)
        u_asg = hard.sum((0, 1)) / (2 * n_img * N)                     # assignment-normalised (reported)
        Pbar = p.mean((0, 1))
        ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1) / np.log(E)
        # per-subject usage and pair frequencies
        S = np.unique(subj); us, pf = [], []
        lo, hi = top.min(-1), top.max(-1)
        pair_id = np.select([(lo == a) & (hi == b) for a, b in PAIRS], range(6))     # n_img, N
        for s in S:
            m = subj == s
            us.append(hard[m].sum((0, 1)) / (2 * m.sum() * N))
            pf.append(np.bincount(pair_id[m].ravel(), minlength=6) / (m.sum() * N))
        us, pf = np.array(us), np.array(pf)
        ys = np.array([y[subj == s][0] for s in S])
        g = int(round(np.sqrt(N)))
        spatial = hard.mean(0) / 2                                     # N, E  assignment-normalised per position
        out["blocks"].append({
            "f_token_normalised": f_tok.tolist(), "u_assignment_normalised": u_asg.tolist(),
            "router_mean_prob": Pbar.tolist(),
            "aux_this_block_token_norm": float(E * (f_tok * Pbar).sum()),
            "aux_this_block_assign_norm": float(E * (u_asg * Pbar).sum()),
            "top1_weight_mass_mean": float(w[..., 0].mean()), "top1_weight_mass_sd": float(w[..., 0].std()),
            "router_entropy_norm_mean": float(ent.mean()), "router_entropy_norm_sd": float(ent.std()),
            "per_subject_usage_mean": us.mean(0).tolist(), "per_subject_usage_sd": us.std(0, ddof=1).tolist(),
            "per_subject_usage_min": us.min(0).tolist(), "per_subject_usage_max": us.max(0).tolist(),
            "pair_freq_mean": dict(zip([f"{a}{b}" for a, b in PAIRS], pf.mean(0).tolist())),
            "pair_freq_sd_across_subjects": dict(zip([f"{a}{b}" for a, b in PAIRS], pf.std(0, ddof=1).tolist())),
            "per_class_usage": {CLASSES[c]: us[ys == c].mean(0).tolist() for c in range(3)},
            "spatial_usage_range": [float(spatial.min()), float(spatial.max())],
            "spatial_usage_sd_over_positions": spatial.std(0).tolist(),
            "_spatial": spatial.reshape(g, g, E).tolist()})
    out["n_test_images"] = int(len(y)); out["n_test_subjects"] = int(len(np.unique(subj)))
    out["uniform_reference"] = {"token_normalised": 0.5, "token_max": 1.0, "assignment_normalised": 0.25,
                                "assignment_max": 0.5, "aux_uniform_token_norm": 2.0, "aux_uniform_assign_norm": 1.0}
    return out


def fig(R):
    fig, ax = plt.subplots(len(R), 8, figsize=(16, 2.3 * len(R)))
    for r, (arch, o) in enumerate(R.items()):
        for li, b in enumerate(o["blocks"][-2:]):
            sp = np.array(b["_spatial"])
            for e in range(4):
                a = ax[r, 4 * li + e]
                im = a.imshow(sp[..., e], vmin=0, vmax=0.5, cmap="viridis")
                a.set_title(f"{arch} blk{len(o['blocks']) - 2 + li + 1} E{e + 1}", fontsize=8); a.axis("off")
    fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.6, label="assignment share at token position (uniform 0.25)")
    fig.savefig(os.path.join(HERE, "figures", "r5_routing_spatial.png"), dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(6)
    R = {a: analyse(a) for a in CK}
    fig(R)
    os.makedirs(os.path.join(HERE, "results_r5"), exist_ok=True)
    json.dump({a: {**o, "blocks": [{k: v for k, v in b.items() if k != "_spatial"} for b in o["blocks"]]}
               for a, o in R.items()}, open(os.path.join(HERE, "results_r5", "routing.json"), "w"), indent=1)
    for a, o in R.items():
        print(a, "aux(test mean)", round(o["aux_loss_mean_test"], 4))
        for b in o["blocks"]:
            print("  f_tok", np.round(b["f_token_normalised"], 3), "u_asg", np.round(b["u_assignment_normalised"], 3),
                  "aux tok/asg", round(b["aux_this_block_token_norm"], 3), round(b["aux_this_block_assign_norm"], 3),
                  "top1", round(b["top1_weight_mass_mean"], 3), "H", round(b["router_entropy_norm_mean"], 3),
                  "subjSD", np.round(b["per_subject_usage_sd"], 3))
