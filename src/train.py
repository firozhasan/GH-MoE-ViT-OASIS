# -*- coding: utf-8 -*-
"""Train + evaluate GH-MoE ViT on one ImageFolder dataset. AMP, cosine LR,
label smoothing, MoE load-balancing aux loss, best-val checkpoint, full metrics,
Grad-CAM export."""
import os, sys, json, time, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(__file__))
from model import build_model
from data import build_loaders
from metrics import evaluate
from gradcam import gradcam_batch, save_grid


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def infer(model, loader, device):
    model.eval(); P, Y = [], []
    for x, y in loader:
        with autocast("cuda", enabled=device.type == "cuda"):
            logit = model(x.to(device), return_aux=False)
        P.append(torch.softmax(logit.float(), -1).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(Y), np.concatenate(P)


def run(name, root, out_dir, img_size=128, epochs=8, batch=64, lr=3e-4, wd=0.05,
        per_class_cap=4000, aux_w=0.01, dim=192, depth=6, n_experts=4, window=4,
        workers=0, seed=0):
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    D = build_loaders(root, img_size, per_class_cap, batch, workers, seed=seed)
    classes = D["classes"]; grid = img_size // 16
    print(f"[{name}] classes={classes} counts={D['counts']} "
          f"train/val/test={D['n_train']}/{D['n_val']}/{D['n_test']}", flush=True)

    model = build_model(len(classes), img_size=img_size, dim=dim, depth=depth,
                        n_experts=n_experts, window=window).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[{name}] GH-MoE ViT params = {n_par/1e6:.2f} M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss(weight=D["class_weights"].to(device), label_smoothing=0.05)
    scaler = GradScaler("cuda", enabled=device.type == "cuda")

    hist, best_f1, best_state = [], -1, None
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot = ntok = 0.0
        for x, y in D["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=device.type == "cuda"):
                logit, aux = model(x)
                loss = ce(logit, y) + aux_w * aux
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tot += loss.item() * x.size(0); ntok += x.size(0)
        sch.step()
        yv, pv = infer(model, D["val"], device)
        m = evaluate(yv, pv, classes)
        hist.append({"epoch": ep, "train_loss": tot / ntok, "val_acc": m["accuracy"],
                     "val_f1_macro": m["f1_macro"], "val_auc_macro": m["roc_auc_macro"],
                     "sec": round(time.time() - t0, 1)})
        print(f"[{name}] ep {ep:02d}/{epochs}  loss={hist[-1]['train_loss']:.4f}  "
              f"val_acc={m['accuracy']:.4f}  val_F1={m['f1_macro']:.4f}  "
              f"val_AUC={m['roc_auc_macro']:.4f}  {hist[-1]['sec']}s", flush=True)
        if m["f1_macro"] > best_f1:
            best_f1 = m["f1_macro"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(out_dir, f"{name}_best.pt"))

    model.load_state_dict(best_state)
    yt, pt = infer(model, D["test"], device)
    test_m = evaluate(yt, pt, classes)
    print(f"\n[{name}] TEST  acc={test_m['accuracy']:.4f}  P={test_m['precision_macro']:.4f}  "
          f"R={test_m['recall_macro']:.4f}  F1={test_m['f1_macro']:.4f}  "
          f"AUC(macro)={test_m['roc_auc_macro']:.4f}", flush=True)
    print(test_m["classification_report"], flush=True)

    # ---- Grad-CAM on a test batch ----
    xb, yb = next(iter(D["test"]))
    cams, preds = gradcam_batch(model, xb[:12], yb[:12], grid, device)
    save_grid(xb[:12].numpy(), cams, yb[:12].numpy(), preds, classes,
              os.path.join(out_dir, f"{name}_gradcam.png"), n=12)

    out = {"dataset": name, "root": root, "classes": classes, "counts": D["counts"],
           "n_params_M": round(n_par / 1e6, 3), "img_size": img_size, "epochs": epochs,
           "batch": batch, "n_experts": n_experts, "window": window, "aux_w": aux_w,
           "history": hist, "test_metrics": {k: v for k, v in test_m.items()
                                             if k != "classification_report"}}
    json.dump(out, open(os.path.join(out_dir, f"{name}_results.json"), "w"), indent=2, default=float)
    print(f"[{name}] wrote {name}_results.json + {name}_best.pt + {name}_gradcam.png", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--img", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cap", type=int, default=4000)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    run(a.name, a.root, a.out, img_size=a.img, epochs=a.epochs, batch=a.batch,
        per_class_cap=a.cap, dim=a.dim, depth=a.depth, n_experts=a.experts,
        window=a.window, workers=a.workers)
