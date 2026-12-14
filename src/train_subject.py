# -*- coding: utf-8 -*-
"""Revision protocol for the OASIS paper: one (architecture, seed) run under a
SUBJECT-ISOLATED split, architecture-family-specific optimisation, and training to
validation convergence (early stopping on validation macro-F1).

Outputs  (results_subject/):
  oasis_<arch>_s<seed>_results.json   metrics (slice-level, subject-level, 3-class), history, routing
  oasis_<arch>_s<seed>_preds.npz      test probabilities, labels, subject ids (for statistics)
  oasis_<arch>_s0_best.pt / _gradcam.png   (seed 0 only, to save disk)
"""
import os, sys, json, time, math, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(__file__))
from data_subject import build_subject_loaders, subject_of
from metrics import evaluate
from backbones import build_arch
from model import MoE
from gradcam_any import gradcam, save_grid

# ---------------------------------------------------------------- per-family recipes
# Pretrained transformers share one recipe (the Hybrid uses the Swin-T recipe it is built on);
# pretrained CNNs (BatchNorm) need a ~10x larger backbone LR to re-adapt BN statistics to MRI;
# from-scratch models get a single higher LR and a longer budget.
RECIPES = {
    "transformer": dict(lr_head=3e-4, lr_bb=3e-5, wd=0.05, max_epochs=30, patience=6, warmup=1),
    "cnn":         dict(lr_head=1e-3, lr_bb=1e-4, wd=1e-4, max_epochs=30, patience=6, warmup=1),
    "scratch":     dict(lr_head=5e-4, lr_bb=5e-4, wd=0.05, max_epochs=40, patience=8, warmup=2),
}
FAMILY = {"vit": "transformer", "swin": "transformer", "maxvit": "transformer", "hybrid": "transformer",
          "resnet": "cnn", "efficientnet": "cnn", "densenet": "cnn",
          "ghmoe": "scratch", "ghmoe_conv": "scratch", "simplecnn": "scratch"}
BATCH = {"vit": 40, "swin": 32, "maxvit": 20, "hybrid": 32, "ghmoe": 64, "ghmoe_conv": 64,
         "resnet": 32, "efficientnet": 32, "densenet": 32, "simplecnn": 32}


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------- MoE routing recorder
class RouteRecorder:
    """Forward hooks on every MoE layer; accumulates Top-2 assignment counts per expert,
    optionally per class label (set .labels before a forward pass)."""
    def __init__(self, model):
        self.moes = [m for m in model.modules() if isinstance(m, MoE)]
        self.enabled = False; self.labels = None
        self.reset(n_classes=1)
        self.h = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(self.moes)]

    def reset(self, n_classes=1):
        E = self.moes[0].n if self.moes else 1
        self.counts = np.zeros((len(self.moes), n_classes, E))

    def _hook(self, li):
        def f(mod, inp, out):
            if not self.enabled:
                return
            topi = out[2].detach()                                   # B,N,k
            B = topi.size(0)
            oh = torch.zeros(*topi.shape[:2], mod.n, device=topi.device).scatter_(-1, topi, 1.0)
            per_sample = oh.sum(1).float().cpu().numpy()              # B,E  (token-slot counts)
            lab = self.labels if self.labels is not None else np.zeros(B, dtype=int)
            for c in np.unique(lab):
                self.counts[li, c] += per_sample[lab == c].sum(0)
        return f

    def fractions(self):                                             # L,C,E  -> f_k
        return self.counts / self.counts.sum(-1, keepdims=True).clip(1)

    def remove(self):
        for h in self.h:
            h.remove()


@torch.no_grad()
def infer(model, loader, device, is_moe, rec=None):
    model.eval(); P, Y = [], []
    for x, y in loader:
        if rec is not None:
            rec.labels = y.numpy()
        with autocast("cuda", enabled=device.type == "cuda"):
            logit = model(x.to(device), return_aux=False) if is_moe else model(x.to(device))
        P.append(torch.softmax(logit.float(), -1).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(Y), np.concatenate(P)


def val_macro_f1(y, p):
    """macro-F1 over the classes present in y (validation has no Moderate subject)."""
    from sklearn.metrics import f1_score
    return float(f1_score(y, p.argmax(1), labels=np.unique(y), average="macro", zero_division=0))


def subject_level(y, P, subj, classes):
    """aggregate slice probabilities per subject (mean), one decision per subject."""
    from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
    S = sorted(set(subj)); subj = np.asarray(subj)
    ys = np.array([y[subj == s][0] for s in S]); Ps = np.stack([P[subj == s].mean(0) for s in S])
    yp = Ps.argmax(1)
    return {"n_subjects": len(S), "accuracy": float(accuracy_score(ys, yp)),
            "balanced_accuracy": float(balanced_accuracy_score(ys, yp)),
            "f1_macro": float(f1_score(ys, yp, labels=list(range(len(classes))), average="macro", zero_division=0)),
            "per_subject": {s: {"true": int(t), "pred": int(q)} for s, t, q in zip(S, ys, yp)}}


def merge_3class(y, P, classes):
    """collapse Mild + Moderate into one 'Mild-or-Moderate (CDR>=1)' class, post hoc."""
    mi, mo = classes.index("MildDemented"), classes.index("ModerateDemented")
    keep = [i for i in range(len(classes)) if i != mo]
    P3 = P[:, keep].copy(); P3[:, keep.index(mi)] += P[:, mo]
    remap = {old: new for new, old in enumerate(keep)}; remap[mo] = remap[mi]
    y3 = np.array([remap[int(t)] for t in y])
    cl3 = [("Mild+ModerateDemented" if i == mi else classes[i]) for i in keep]
    m = evaluate(y3, P3, cl3)
    return {k: v for k, v in m.items() if k != "classification_report"}


def class_diverse_batch(loader, per_class=3, n_classes=4):
    xs, ys, need = [], [], {c: per_class for c in range(n_classes)}
    for x, y in loader:
        for i in range(len(y)):
            c = int(y[i])
            if need.get(c, 0) > 0:
                xs.append(x[i]); ys.append(c); need[c] -= 1
        if all(v <= 0 for v in need.values()):
            break
    return torch.stack(xs), torch.tensor(ys)


def run(arch, seed, root="data/oasis", out_dir="results_subject", img_size=224, aux_w=0.01,
        workers=0, max_epochs=None, caps=(1400, 300, 300), split="subject"):
    seed_all(seed)
    R = dict(RECIPES[FAMILY[arch]])
    if max_epochs:
        R["max_epochs"] = max_epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"oasis_{arch}_s{seed}"
    D = build_subject_loaders(root, img_size, BATCH[arch], workers, seed=seed, caps=caps, split=split)
    classes = D["classes"]; nC = len(classes)
    print(f"[{tag}] recipe={FAMILY[arch]} {R}  slices train/val/test={D['n_train']}/{D['n_val']}/{D['n_test']}  "
          f"subjects={D['manifest']['n_subjects']}", flush=True)

    model, is_moe, tgt = build_arch(arch, nC, img_size)
    model.to(device)
    n_par = sum(p.numel() for p in model.parameters())

    if hasattr(model, "group_params"):
        bb, new = model.group_params()
    elif FAMILY[arch] != "scratch":
        head_keys = ("head", "fc", "classifier")
        bb = [p for n, p in model.named_parameters() if not n.startswith(head_keys)]
        new = [p for n, p in model.named_parameters() if n.startswith(head_keys)]
    else:
        bb, new = [], list(model.parameters())
    groups = [{"params": new, "lr": R["lr_head"]}] + ([{"params": bb, "lr": R["lr_bb"]}] if bb else [])
    opt = torch.optim.AdamW(groups, weight_decay=R["wd"])
    steps_ep = len(D["train"]); total = steps_ep * R["max_epochs"]; warm = steps_ep * R["warmup"]
    lam = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    ce = nn.CrossEntropyLoss(weight=D["class_weights"].to(device), label_smoothing=0.05)
    scaler = GradScaler("cuda", enabled=device.type == "cuda")

    rec = RouteRecorder(model) if is_moe else None
    route_trace = []                                   # expert load during early training + per epoch
    hist, best_f1, best_state, best_ep, bad = [], -1, None, 0, 0
    for ep in range(1, R["max_epochs"] + 1):
        model.train(); t0 = time.time(); tot = ntok = 0.0
        if rec: rec.reset(1); rec.enabled = True
        for it, (x, y) in enumerate(D["train"]):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            if rec: rec.labels = None
            with autocast("cuda", enabled=device.type == "cuda"):
                if is_moe:
                    logit, aux = model(x); loss = ce(logit, y) + aux_w * aux
                else:
                    logit = model(x); loss = ce(logit, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item() * x.size(0); ntok += x.size(0)
            if rec and ep == 1 and it % 10 == 0:       # fine-grained trace in epoch 1 (collapse check)
                route_trace.append({"epoch": ep, "iter": it, "aux": float(aux.item()),
                                    "f": rec.fractions()[:, 0, :].tolist()})
                rec.reset(1)
        if rec:
            route_trace.append({"epoch": ep, "iter": -1, "f": rec.fractions()[:, 0, :].tolist()})
            rec.enabled = False
        yv, pv = infer(model, D["val"], device, is_moe)
        vf1 = val_macro_f1(yv, pv)
        hist.append({"epoch": ep, "train_loss": tot / ntok, "val_acc": float((pv.argmax(1) == yv).mean()),
                     "val_f1_macro": vf1, "sec": round(time.time() - t0, 1)})
        print(f"[{tag}] ep {ep:02d}/{R['max_epochs']}  loss={hist[-1]['train_loss']:.4f}  "
              f"val_acc={hist[-1]['val_acc']:.4f}  val_F1={vf1:.4f}  {hist[-1]['sec']}s", flush=True)
        if vf1 > best_f1:
            best_f1, best_ep, bad = vf1, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= R["patience"]:
                print(f"[{tag}] early stop at ep {ep} (best ep {best_ep}, val F1 {best_f1:.4f})", flush=True)
                break

    model.load_state_dict(best_state)
    if seed == 0:
        torch.save(best_state, os.path.join(out_dir, f"{tag}_best.pt"))

    if rec: rec.reset(nC); rec.enabled = True
    yt, pt = infer(model, D["test"], device, is_moe, rec)
    routing_test = rec.fractions().tolist() if rec else None
    if rec: rec.enabled = False; rec.remove()
    subj = [subject_of(p) for p, _ in D["items"]["test"]]
    np.savez_compressed(os.path.join(out_dir, f"{tag}_preds.npz"), y=yt, p=pt, subj=np.array(subj))

    tm = evaluate(yt, pt, classes)
    sl = subject_level(yt, pt, subj, classes)
    m3 = merge_3class(yt, pt, classes)
    print(f"[{tag}] TEST acc={tm['accuracy']:.4f} F1={tm['f1_macro']:.4f} AUC={tm['roc_auc_macro']:.4f} | "
          f"subject acc={sl['accuracy']:.4f} F1={sl['f1_macro']:.4f} | 3-class F1={m3['f1_macro']:.4f}", flush=True)

    if seed == 0:
        xb, yb = class_diverse_batch(D["test"], per_class=3, n_classes=nC)
        cams, preds = gradcam(model, tgt, xb, yb, device, is_moe)
        save_grid(xb.numpy(), cams, yb.numpy(), preds, classes, os.path.join(out_dir, f"{tag}_gradcam.png"),
                  title=f"Grad-CAM {arch} (subject-level split, seed 0)", n=len(xb))

    out = {"arch": arch, "seed": seed, "family": FAMILY[arch], "recipe": R, "batch": BATCH[arch],
           "classes": classes, "n_params_M": round(n_par / 1e6, 3), "img_size": img_size,
           "epochs_run": len(hist), "best_epoch": best_ep, "best_val_f1": best_f1, "history": hist,
           "split": D["manifest"],
           "test_metrics": {k: v for k, v in tm.items() if k != "classification_report"},
           "subject_metrics": sl, "three_class_metrics": m3,
           "routing_test_per_class": routing_test, "routing_trace": route_trace}
    json.dump(out, open(os.path.join(out_dir, f"{tag}_results.json"), "w"), indent=2, default=float)
    print(f"[{tag}] done", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(FAMILY))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default="data/oasis")
    ap.add_argument("--out", default="results_subject")
    ap.add_argument("--max_epochs", type=int, default=None)
    ap.add_argument("--caps", type=int, nargs=3, default=[1400, 300, 300])
    ap.add_argument("--split", default="subject", choices=["subject", "slice"])
    a = ap.parse_args()
    run(a.arch, a.seed, a.root, a.out, max_epochs=a.max_epochs, caps=tuple(a.caps), split=a.split)
