# -*- coding: utf-8 -*-
"""Fine-tune / train one architecture on one dataset, evaluate with the full
metric suite, export Grad-CAM. Works for vit / swin / maxvit / hybrid / ghmoe."""
import os, sys, json, time, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(__file__))
from data import build_loaders
from metrics import evaluate
from backbones import build_arch
from gradcam_any import gradcam, save_grid


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def infer(model, loader, device, is_moe):
    model.eval(); P, Y = [], []
    for x, y in loader:
        with autocast("cuda", enabled=device.type == "cuda"):
            logit = model(x.to(device), return_aux=False) if is_moe else model(x.to(device))
        P.append(torch.softmax(logit.float(), -1).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(Y), np.concatenate(P)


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


def run(arch, name, root, out_dir, img_size=224, epochs=6, batch=32, lr_head=3e-4,
        lr_bb=1e-5, wd=0.05, per_class_cap=2500, aux_w=0.01, workers=0, seed=0):
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    D = build_loaders(root, img_size, per_class_cap, batch, workers, seed=seed)
    classes = D["classes"]; nC = len(classes)
    print(f"[{arch}/{name}] classes={nC} train/val/test={D['n_train']}/{D['n_val']}/{D['n_test']}", flush=True)

    model, is_moe, tgt = build_arch(arch, nC, img_size)
    model.to(device)
    n_par = sum(p.numel() for p in model.parameters())

    # param groups: pretrained backbone at a low LR, new modules higher
    if hasattr(model, "group_params"):
        bb, new = model.group_params()
    elif arch in ("vit", "swin", "maxvit", "resnet", "efficientnet", "densenet"):
        head_keys = ("head", "fc", "classifier")
        bb = [p for n, p in model.named_parameters() if not n.startswith(head_keys)]
        new = [p for n, p in model.named_parameters() if n.startswith(head_keys)]
    else:                                              # ghmoe / simplecnn: all "new" (from scratch)
        bb, new = [], list(model.parameters())
    groups = [{"params": new, "lr": lr_head}]
    if bb:
        groups.append({"params": bb, "lr": lr_bb})
    opt = torch.optim.AdamW(groups, weight_decay=wd)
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
                if is_moe:
                    logit, aux = model(x); loss = ce(logit, y) + aux_w * aux
                else:
                    logit = model(x); loss = ce(logit, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tot += loss.item() * x.size(0); ntok += x.size(0)
        sch.step()
        yv, pv = infer(model, D["val"], device, is_moe)
        m = evaluate(yv, pv, classes)
        hist.append({"epoch": ep, "train_loss": tot / ntok, "val_acc": m["accuracy"],
                     "val_f1_macro": m["f1_macro"], "val_auc_macro": m["roc_auc_macro"],
                     "sec": round(time.time() - t0, 1)})
        print(f"[{arch}/{name}] ep {ep:02d}/{epochs}  loss={hist[-1]['train_loss']:.4f}  "
              f"val_acc={m['accuracy']:.4f}  val_F1={m['f1_macro']:.4f}  "
              f"val_AUC={m['roc_auc_macro']:.4f}  {hist[-1]['sec']}s", flush=True)
        if m["f1_macro"] > best_f1:
            best_f1 = m["f1_macro"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(out_dir, f"{name}_{arch}_best.pt"))
    yt, pt = infer(model, D["test"], device, is_moe)
    tm = evaluate(yt, pt, classes)
    print(f"[{arch}/{name}] TEST acc={tm['accuracy']:.4f} P={tm['precision_macro']:.4f} "
          f"R={tm['recall_macro']:.4f} F1={tm['f1_macro']:.4f} AUC={tm['roc_auc_macro']:.4f}", flush=True)

    xb, yb = class_diverse_batch(D["test"], per_class=3, n_classes=nC)
    cams, preds = gradcam(model, tgt, xb, yb, device, is_moe)
    save_grid(xb.numpy(), cams, yb.numpy(), preds, classes,
              os.path.join(out_dir, f"{name}_{arch}_gradcam.png"),
              title=f"Grad-CAM  {arch}  on  {name}", n=len(xb))

    out = {"arch": arch, "dataset": name, "classes": classes, "n_params_M": round(n_par / 1e6, 3),
           "img_size": img_size, "epochs": epochs, "batch": batch, "history": hist,
           "test_metrics": {k: v for k, v in tm.items() if k != "classification_report"}}
    json.dump(out, open(os.path.join(out_dir, f"{name}_{arch}_results.json"), "w"), indent=2, default=float)
    print(f"[{arch}/{name}] wrote {name}_{arch}_results.json / _best.pt / _gradcam.png", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["vit", "swin", "maxvit", "hybrid", "ghmoe",
                                                       "resnet", "efficientnet", "densenet", "simplecnn"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cap", type=int, default=2500)
    a = ap.parse_args()
    run(a.arch, a.name, a.root, a.out, img_size=a.img, epochs=a.epochs, batch=a.batch,
        per_class_cap=a.cap)
