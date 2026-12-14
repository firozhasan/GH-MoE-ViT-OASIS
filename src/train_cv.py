# -*- coding: utf-8 -*-
"""Second-revision protocol: one (experiment, architecture, fold) run of subject-level stratified 5-fold
cross-validation, three classes trained directly (CDR 0 / 0.5 / >= 1), family-specific optimisation and early
stopping on validation macro F1 (src/train_subject.py recipes).

Experiments (results_cv/<exp>/):
  t88m_age60  primary: official skull-stripped T88 images, MTL-to-ventricle band, age >= 60, CDR-labelled
  t88u_age60  preprocessing ablation: the same slices before brain masking
  kag_all     community slice set, all ages (subjects without CDR = CDR 0)      -- age-confound analysis
  kag_age60   community slice set, age >= 60, CDR-labelled                       -- age-confound analysis
Outputs per run: <arch>_f<fold>_results.json, <arch>_f<fold>_preds.npz (val + test probabilities, labels,
subject ids), and for fold 0 of selected models a half-precision checkpoint for the explainability analysis."""
import os, sys, json, time, math, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(__file__))
from data_cv import build_cv_loaders, SUBJ_RE
from metrics import evaluate
from backbones import build_arch, llrd_groups
from train_subject import RECIPES, FAMILY, BATCH, RouteRecorder, infer, seed_all, val_macro_f1, subject_level

EXPS = {"t88m_age60": ("t88m", "age60"), "t88u_age60": ("t88u", "age60"),
        "kag_all": ("kag", "all"), "kag_age60": ("kag", "age60")}
FAMILY.update({"swin_reg": "transformer", "hybrid_reg": "transformer", "swin_dense": "transformer",
               "hybrid_nogate": "transformer", "hybrid_dense": "transformer", "hybrid_nofusion": "transformer",
               "hybrid_nomonitor": "transformer", "vit_tiny_conv": "scratch"})
BATCH.update({"swin_reg": 32, "hybrid_reg": 32, "swin_dense": 32, "hybrid_nogate": 32, "hybrid_dense": 32,
              "hybrid_nofusion": 32, "hybrid_nomonitor": 32, "vit_tiny_conv": 64})
REG = {"swin_reg", "hybrid_reg"}                 # LLRD 0.75 + frozen patch embedding / stage 1 + drop-path 0.2
KEEP_CKPT = {"hybrid", "ghmoe_conv", "swin", "vit", "resnet", "simplecnn", "ghmoe", "swin_dense", "vit_tiny_conv"}


def run(exp, arch, fold, repeat=0, out_root="results_cv", aux_w=0.01, workers=0, seed_rep=0, inner=None,
        leak=None, lr_mult=1.0, val_only=False):
    """round-5 variants (all written outside results_cv/<exp>/ by run_r5.py):
       seed_rep k  : new training seed (init, augmentation, batch order) on the *same* subject folds
       inner j     : nested inner fold j of the outer training set (outer test subjects untouched)
       leak cond   : three-class controlled leakage experiment, cond in {isolated, leaky}; seed_rep = seed
       lr_mult m   : validation-only learning-rate sensitivity (both LR groups x m); with val_only the test
                     subjects are never loaded into the model"""
    seed = 100 * repeat + fold + 1000 * seed_rep + (0 if inner is None else 10 * (inner + 1))
    seed_all(seed)
    R = dict(RECIPES[FAMILY[arch]])
    if lr_mult != 1.0:
        R["lr_head"] *= lr_mult; R["lr_bb"] *= lr_mult
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(out_root, exp); os.makedirs(out_dir, exist_ok=True)
    tag = (f"{arch}" + (f"_leak-{leak}" if leak else "") + f"_f{fold}" + (f"_r{repeat}" if repeat else "")
           + (f"_i{inner}" if inner is not None else "") + (f"_s{seed_rep}" if seed_rep else "")
           + (f"_lr{lr_mult:g}" if lr_mult != 1.0 else ""))
    variant = bool(seed_rep or inner is not None or leak or lr_mult != 1.0)
    D = build_cv_loaders(*EXPS[exp], fold=fold, repeat=repeat, batch=BATCH[arch], workers=workers, inner=inner,
                         leak=leak, seed=seed_rep, shuffle_seed=seed if variant else None)
    classes = D["classes"]; nC = len(classes)
    print(f"[{exp}/{tag}] recipe={FAMILY[arch]} {R} slices train/val/test={D['n_train']}/{D['n_val']}/{D['n_test']} "
          f"subjects={D['manifest']['n_subjects']}", flush=True)

    model, is_moe, tgt = build_arch(arch, nC)
    model.to(device)
    n_par = sum(p.numel() for p in model.parameters())
    if arch in REG:
        groups = llrd_groups(model, R["lr_head"], R["lr_bb"], decay=0.75, freeze_stages=1)
    else:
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
    rec = RouteRecorder(model) if is_moe and arch != "hybrid_dense" else None

    hist, best_f1, best_state, best_ep, bad = [], -1, None, 0, 0
    t_start = time.time()
    for ep in range(1, R["max_epochs"] + 1):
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
            scaler.unscale_(opt); nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item() * x.size(0); ntok += x.size(0)
        yv, pv = infer(model, D["val"], device, is_moe)
        vf1 = val_macro_f1(yv, pv)
        hist.append({"epoch": ep, "train_loss": tot / ntok, "val_acc": float((pv.argmax(1) == yv).mean()),
                     "val_f1_macro": vf1, "sec": round(time.time() - t0, 1)})
        print(f"[{exp}/{tag}] ep {ep:02d}/{R['max_epochs']} loss={hist[-1]['train_loss']:.4f} "
              f"val_acc={hist[-1]['val_acc']:.4f} val_F1={vf1:.4f} {hist[-1]['sec']}s", flush=True)
        if vf1 > best_f1:
            best_f1, best_ep, bad = vf1, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= R["patience"]:
                print(f"[{exp}/{tag}] early stop at ep {ep} (best ep {best_ep}, val F1 {best_f1:.4f})", flush=True)
                break
    train_sec = time.time() - t_start

    model.load_state_dict(best_state)
    if val_only:
        out = {"exp": exp, "arch": arch, "fold": fold, "repeat": repeat, "seed_rep": seed_rep, "seed": seed,
               "lr_mult": lr_mult, "recipe": R, "epochs_run": len(hist), "best_epoch": best_ep,
               "best_val_f1": best_f1, "train_sec": round(train_sec), "history": hist, "val_only": True}
        json.dump(out, open(os.path.join(out_dir, f"{tag}_results.json"), "w"), indent=2, default=float)
        print(f"[{exp}/{tag}] validation-only run done (test subjects not evaluated)", flush=True)
        return out
    if fold == 0 and repeat == 0 and not variant and arch in KEEP_CKPT:
        torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in best_state.items()},
                   os.path.join(out_dir, f"{tag}_best.pt"))
    yv, pv = infer(model, D["val"], device, is_moe)
    if rec: rec.reset(nC); rec.enabled = True
    yt, pt = infer(model, D["test"], device, is_moe, rec)
    routing = rec.fractions().tolist() if rec else None
    if rec: rec.enabled = False; rec.remove()
    subj_te = [SUBJ_RE.search(os.path.basename(p)).group(1) for p, _ in D["items"]["test"]]
    subj_va = [SUBJ_RE.search(os.path.basename(p)).group(1) for p, _ in D["items"]["val"]]
    np.savez_compressed(os.path.join(out_dir, f"{tag}_preds.npz"), y=yt, p=pt, subj=np.array(subj_te),
                        path=np.array([os.path.basename(p) for p, _ in D["items"]["test"]]),
                        yv=yv, pv=pv, subjv=np.array(subj_va))
    tm = evaluate(yt, pt, classes)
    sl = subject_level(yt, pt, subj_te, classes)
    print(f"[{exp}/{tag}] TEST acc={tm['accuracy']:.4f} F1={tm['f1_macro']:.4f} AUC={tm['roc_auc_macro']:.4f} | "
          f"subject bal.acc={sl['balanced_accuracy']:.4f} F1={sl['f1_macro']:.4f}", flush=True)
    out = {"exp": exp, "arch": arch, "fold": fold, "repeat": repeat, "seed_rep": seed_rep, "seed": seed,
           "inner": inner, "leak": leak, "lr_mult": lr_mult, "family": FAMILY[arch], "recipe": R,
           "regularised": arch in REG, "batch": BATCH[arch], "classes": classes, "n_params_M": round(n_par / 1e6, 3),
           "epochs_run": len(hist), "best_epoch": best_ep, "best_val_f1": best_f1, "train_sec": round(train_sec),
           "history": hist, "split": D["manifest"],
           "test_metrics": {k: v for k, v in tm.items() if k != "classification_report"},
           "subject_metrics": sl, "routing_test_per_class": routing}
    json.dump(out, open(os.path.join(out_dir, f"{tag}_results.json"), "w"), indent=2, default=float)
    print(f"[{exp}/{tag}] done", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPS))
    ap.add_argument("--arch", required=True, choices=list(FAMILY))
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--out", default="results_cv")
    ap.add_argument("--seed_rep", type=int, default=0)
    ap.add_argument("--inner", type=int, default=None)
    ap.add_argument("--leak", choices=["isolated", "leaky"], default=None)
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--val_only", action="store_true")
    a = ap.parse_args()
    run(a.exp, a.arch, a.fold, a.repeat, a.out, seed_rep=a.seed_rep, inner=a.inner, leak=a.leak,
        lr_mult=a.lr_mult, val_only=a.val_only)
