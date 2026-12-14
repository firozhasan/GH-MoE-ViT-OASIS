# -*- coding: utf-8 -*-
"""Volumetric learning (Reviewer 2.3): a 3-D CNN on whole-brain volumes instead of 27 axial slices.
Input: the official OASIS-1 skull-stripped T88 volume (176 x 208 x 176, 1 mm, fixed atlas brain mask), averaged in
2 x 2 x 2 blocks to 88 x 104 x 88 (2 mm), divided by the 99.5th percentile of brain voxels (as the slices).
Model: a small 3-D residual network trained from scratch (stem 3^3 conv 24 ch; four stages 24-48-96-192 with
stride-2 downsampling; two residual blocks per stage; instance norm; global average pooling; dropout 0.3).
Protocol: the same subject folds and validation subjects as the primary analysis (fold_split), class-weighted
cross-entropy with label smoothing 0.05, AdamW (lr 5e-4, weight decay 0.05), 2 warm-up epochs then cosine decay,
at most 60 epochs, early stopping on validation macro F1 (patience 10), AMP. Augmentation: left-right flip,
random shift of up to 4 voxels per axis, intensity scale 0.9-1.1.
Output: results_ra1/vol3d[_full]/vol3d_f<k>[_s<r>]_{preds.npz,results.json} with one prediction per subject
(y, p, subj), and the fold-0 / full checkpoints.
Usage: python src/train_vol3d.py --fold 0 [--seed_rep 1] | --split full [--seed_rep 1]"""
import os, sys, json, time, math, argparse, glob
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(__file__))
from data_cv import cohort_subjects, fold_split
from train_ra1 import full_split, f1_present, subject_summary
from train_subject import seed_all

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(HERE, "data", "cache")


def to2mm(v, mask=None):
    v = v.astype(np.float32); m = (v > 0) if mask is None else mask
    s = np.percentile(v[m], 99.5)
    v = (v / s).reshape(88, 2, 104, 2, 88, 2).mean((1, 3, 5))
    return v.astype(np.float16)


def load_oasis1(subjects):
    fn = os.path.join(CACHE, "oasis1_t88m_2mm.npz")
    if os.path.exists(fn):
        z = np.load(fn)
        if all(s in z.files for s in subjects):
            return {s: z[s] for s in subjects}
    os.makedirs(CACHE, exist_ok=True)
    V = {s: to2mm(np.load(os.path.join(HERE, "data", "oasis1_vol", f"{s}.npz"))["masked"]) for s in subjects}
    np.savez(fn, **V)
    return V


def load_ours(dir_name, subjects):
    """volumes from src/prep_t88_ours.py (masked image, fixed atlas mask)"""
    out = {}
    for s in subjects:
        z = np.load(os.path.join(HERE, "data", dir_name, "vol", f"{s}.npz"))
        out[s] = to2mm(z["masked"], z["mask"] > 0)
    return out


class Res3(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False); self.n1 = nn.InstanceNorm3d(cout, affine=True)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False); self.n2 = nn.InstanceNorm3d(cout, affine=True)
        self.sk = None if (cin == cout and stride == 1) else nn.Sequential(nn.Conv3d(cin, cout, 1, stride, bias=False),
                                                                          nn.InstanceNorm3d(cout, affine=True))

    def forward(self, x):
        h = F.leaky_relu(self.n1(self.c1(x)), 0.01); h = self.n2(self.c2(h))
        return F.leaky_relu(h + (x if self.sk is None else self.sk(x)), 0.01)


class Net3D(nn.Module):
    def __init__(self, n_classes=3, w=(24, 48, 96, 192), drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, w[0], 3, 1, 1, bias=False), nn.InstanceNorm3d(w[0], affine=True), nn.LeakyReLU(0.01))
        layers, cin = [], w[0]
        for i, c in enumerate(w):
            layers += [Res3(cin, c, 2), Res3(c, c, 1)]; cin = c
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout(drop); self.fc = nn.Linear(cin, n_classes)

    def forward(self, x):
        return self.fc(self.drop(self.body(self.stem(x)).mean((2, 3, 4))))


def augment(x, rng):
    if rng.random() < 0.5:
        x = torch.flip(x, dims=[2])                                   # left-right (first spatial axis of T88)
    sh = [int(v) for v in rng.integers(-4, 5, 3)]
    x = torch.roll(x, shifts=sh, dims=[2, 3, 4])
    return x * float(rng.uniform(0.9, 1.1))


@torch.no_grad()
def predict(model, V, S, dev):
    model.eval(); P = []
    for i in range(0, len(S), 8):
        x = torch.from_numpy(np.stack([V[s] for s in S[i:i + 8]])[:, None].astype(np.float32)).to(dev)
        with autocast("cuda", enabled=dev.type == "cuda"):
            P.append(torch.softmax(model(x).float(), -1).cpu().numpy())
    return np.concatenate(P)


def run(fold=0, split="cv", seed_rep=0, max_epochs=60, patience=10, lr=5e-4, wd=0.05, bs=4, warm=2):
    subjects, _, lab = cohort_subjects("t88m", "age60")
    if split == "cv":
        tr, va, te = fold_split(subjects, lab, fold); seed = 500 + fold + 1000 * seed_rep
    else:
        tr, va, te = full_split(subjects, lab, seed=seed_rep); seed = 7500 + 1000 * seed_rep
    seed_all(seed); rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    V = load_oasis1(subjects)
    out_dir = os.path.join(HERE, "results_ra1", "vol3d" + ("_full" if split == "full" else "")); os.makedirs(out_dir, exist_ok=True)
    tag = "vol3d" + (f"_f{fold}" if split == "cv" else "_full") + (f"_s{seed_rep}" if seed_rep else "")
    ytr = np.array([lab[s] for s in tr]); w = len(ytr) / (3 * np.bincount(ytr, minlength=3).clip(1))
    model = Net3D().to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps_ep = math.ceil(len(tr) / bs); total = max_epochs * steps_ep
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (warm * steps_ep)) *
                                            0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev), label_smoothing=0.05)
    scaler = GradScaler(enabled=dev.type == "cuda")
    best, best_ep, bad, hist, best_state = -1, 0, 0, [], None
    yv = np.array([lab[s] for s in va]); t_start = time.time()
    for ep in range(1, max_epochs + 1):
        model.train(); order = rng.permutation(len(tr)); tl = 0.0
        for i in range(0, len(tr), bs):
            idx = order[i:i + bs]
            x = torch.from_numpy(np.stack([V[tr[j]] for j in idx])[:, None].astype(np.float32)).to(dev)
            x = augment(x, rng); y = torch.tensor([lab[tr[j]] for j in idx], device=dev)
            with autocast("cuda", enabled=dev.type == "cuda"):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            tl += float(loss) * len(idx)
        pv = predict(model, V, va, dev); vf1 = f1_present(yv, pv.argmax(1))
        hist.append({"ep": ep, "loss": tl / len(tr), "val_f1": vf1})
        print(f"[{tag}] ep {ep:02d} loss={tl / len(tr):.4f} val_F1={vf1:.4f}", flush=True)
        if vf1 > best:
            best, best_ep, bad = vf1, ep, 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    if split == "full" or fold == 0:
        torch.save(best_state, os.path.join(out_dir, f"{tag}_best.pt"))
    res = {"arch": "vol3d", "fold": fold if split == "cv" else None, "split": split, "seed_rep": seed_rep, "seed": seed,
           "n_params_M": round(n_par / 1e6, 3), "best_epoch": best_ep, "best_val_f1": best, "epochs_run": len(hist),
           "train_sec": round(time.time() - t_start), "history": hist, "recipe": {"lr": lr, "wd": wd, "bs": bs,
           "max_epochs": max_epochs, "patience": patience, "warmup": warm}, "subjects": {"train": tr, "val": va, "test": te}}
    save = {"yv": yv, "pv": predict(model, V, va, dev), "subjv": np.array(va)}
    if te:
        yt = np.array([lab[s] for s in te]); pt = predict(model, V, te, dev)
        save.update({"y": yt, "p": pt, "subj": np.array(te)}); res["test_subject_metrics"] = subject_summary(yt, pt)
    np.savez_compressed(os.path.join(out_dir, f"{tag}_preds.npz"), **save)
    json.dump(res, open(os.path.join(out_dir, f"{tag}_results.json"), "w"), indent=2, default=float)
    print(f"[{tag}] done {json.dumps(res.get('test_subject_metrics', {}))}", flush=True)


def external(tags=None):
    """apply the full-cohort 3-D models to OASIS-2 (and the fold-0 model to the re-processed fold-0 test subjects)"""
    sys.path.insert(0, os.path.dirname(__file__))
    from external_ra1 import oasis2_items
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f2, l2 = oasis2_items(); S2 = sorted(f2); V2 = load_ours("oasis2_t88", S2)
    od = os.path.join(HERE, "results_ra1", "external"); os.makedirs(od, exist_ok=True)
    for ck in sorted(glob.glob(os.path.join(HERE, "results_ra1", "vol3d_full", "*_best.pt"))):
        m = Net3D().to(dev); m.load_state_dict(torch.load(ck, map_location="cpu")); tag = os.path.basename(ck)[:-8]
        np.savez_compressed(os.path.join(od, f"vol3d_full__{tag}__oasis2.npz"), y=np.array([l2[s] for s in S2]),
                            p=predict(m, V2, S2, dev), subj=np.array(S2))
        print("wrote", tag, flush=True)
    subjects, _, lab = cohort_subjects("t88m", "age60"); _, _, te = fold_split(subjects, lab, 0)
    ck = os.path.join(HERE, "results_ra1", "vol3d", "vol3d_f0_best.pt")
    if os.path.exists(ck) and all(os.path.exists(os.path.join(HERE, "data", "oasis1_ours", "vol", f"{s}.npz")) for s in te):
        m = Net3D().to(dev); m.load_state_dict(torch.load(ck, map_location="cpu")); Vt = load_ours("oasis1_ours", te)
        np.savez_compressed(os.path.join(od, "cv_f0__vol3d_f0__oasis1ours_f0test.npz"), y=np.array([lab[s] for s in te]),
                            p=predict(m, Vt, te, dev), subj=np.array(te))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--split", choices=["cv", "full"], default="cv")
    ap.add_argument("--seed_rep", type=int, default=0); ap.add_argument("--external", action="store_true")
    a = ap.parse_args()
    external() if a.external else run(a.fold, a.split, a.seed_rep)
