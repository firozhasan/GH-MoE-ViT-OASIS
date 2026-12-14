# -*- coding: utf-8 -*-
"""IEEE Access revision 1: new training modes on the primary protocol (t88m_age60: official skull-stripped T88
band, 198 participants aged >= 60, three CDR classes, the same subject folds, family recipes and early-stopping
rule as src/train_cv.py).

  --head ordinal   (Reviewer 2, point 4) slice-level ordinal regression with a CORAL head (Cao, Mirjalili and
                   Raschka, Pattern Recognit. Lett. 2020): the last layer gives one shared score s(x); two learnable
                   thresholds give logit P(CDR > 0) = s + b0 and logit P(CDR >= 1) = s + b1. Loss: class-weighted
                   sum of the two binary cross-entropies (class weights as for the nominal models). Prediction: the
                   number of thresholds passed (P > 0.5). Class probabilities for AUC/calibration:
                   (1 - q0, q0 - min(q0, q1), min(q0, q1)).
  --mil            (Reviewer 2, point 3) subject-level multi-slice model: the slice encoder (the same pretrained
                   network as the slice models, classification layer removed) embeds all 27 band slices of a
                   participant; a learned slice-position embedding is added and gated attention pooling (Ilse,
                   Tomczak and Welling, ICML 2018) gives one participant representation and one prediction. Trained
                   end to end on participant labels (class-weighted cross-entropy, label smoothing 0.05); one
                   participant per forward pass, gradients accumulated over 4 participants. Early stopping on
                   validation participant macro F1. Attention weights per slice are saved.
  --split full     (Reviewer 2, point 7) development model for the external OASIS-2 validation: trained once on all
                   198 OASIS-1 participants, 15 % of each class held out for early stopping (as inside every CV
                   fold); the checkpoint is saved.
Outputs: results_ra1/<group>/<tag>_results.json, <tag>_preds.npz, <tag>_best.pt"""
import os, sys, json, time, math, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from data import ImgDS
from data_cv import cohort_subjects, fold_split, SUBJ_RE, CLASSES, PadSquare
from backbones import build_arch, TIMM_NAMES
from train_subject import RECIPES, seed_all
from train_cv import FAMILY, BATCH

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_ROOT = os.path.join(HERE, "results_ra1")
MEAN, STD = [0.5] * 3, [0.5] * 3


def transforms(img_size=224):
    tr = T.Compose([PadSquare(), T.Resize((img_size + 16, img_size + 16)), T.RandomCrop(img_size),
                    T.RandomHorizontalFlip(), T.ColorJitter(0.1, 0.1), T.ToTensor(), T.Normalize(MEAN, STD)])
    ev = T.Compose([PadSquare(), T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    return tr, ev


def full_split(subjects, labels, seed=0, val_frac=0.15):
    """all 198 participants: 15 % of each class for early stopping, the rest for training (no test set)."""
    rng = random.Random(9000 + seed); tr, va = [], []
    for c in sorted(set(labels.values())):
        cs = sorted(s for s in subjects if labels[s] == c); rng.shuffle(cs)
        n_va = max(1, int(round(val_frac * len(cs))))
        va += cs[:n_va]; tr += cs[n_va:]
    assert not set(tr) & set(va)
    return sorted(tr), sorted(va), []


def class_weights(labels_list):
    y = np.asarray(labels_list)
    return torch.tensor(len(y) / (3 * np.bincount(y, minlength=3).clip(1)), dtype=torch.float32)


# ------------------------------------------------------------------ ordinal (CORAL) head
class Coral(nn.Module):
    def __init__(self, net, is_moe):
        super().__init__()
        self.net, self.is_moe = net, is_moe
        self.bias = nn.Parameter(torch.tensor([0.5, -0.5]))

    def group_params(self):
        if hasattr(self.net, "group_params"):
            bb, _ = self.net.group_params()
        else:
            hk = ("head", "fc", "classifier")
            bb = [p for n, p in self.net.named_parameters() if not n.startswith(hk)]
        ids = {id(p) for p in bb}
        return bb, [p for p in self.parameters() if id(p) not in ids]

    def forward(self, x, return_aux=True):
        out = self.net(x, return_aux=True) if self.is_moe else self.net(x)
        s, aux = out if self.is_moe else (out, None)
        logits = s[:, :1].float() + self.bias
        return (logits, aux) if (self.is_moe and return_aux) else logits


def coral_loss(logits, y, w):
    lev = torch.stack([(y > k).float() for k in range(logits.size(1))], 1)
    l = F.binary_cross_entropy_with_logits(logits.float(), lev, reduction="none").sum(1)
    return (l * w[y]).sum() / w[y].sum()


def coral_probs(logits):
    q = torch.sigmoid(logits.float()); q1 = torch.minimum(q[:, 1], q[:, 0])
    return torch.stack([1 - q[:, 0], q[:, 0] - q1, q1], 1), q


# ------------------------------------------------------------------ multi-slice (attention MIL) model
class MILNet(nn.Module):
    def __init__(self, arch, n_slices=27, n_classes=3, att_dim=128, drop=0.25):
        super().__init__()
        enc, is_moe, _ = build_arch(arch, n_classes)
        if hasattr(enc, "head_fuse"):                       # Hybrid / Swin-T + standard blocks: keep the fused feature
            enc.head = nn.Identity(); D = enc.head_fuse.out_features
        elif arch in TIMM_NAMES:
            enc.reset_classifier(0); D = enc.num_features
        else:
            raise ValueError(arch)
        self.enc, self.is_moe, self.S = enc, is_moe, n_slices
        self.pos = nn.Parameter(torch.zeros(1, n_slices, D)); nn.init.trunc_normal_(self.pos, std=.02)
        self.V, self.U, self.w = nn.Linear(D, att_dim), nn.Linear(D, att_dim), nn.Linear(att_dim, 1)
        self.drop = nn.Dropout(drop); self.cls = nn.Linear(D, n_classes)

    def group_params(self):
        bb = list(self.enc.backbone.parameters()) if hasattr(self.enc, "backbone") else list(self.enc.parameters())
        ids = {id(p) for p in bb}
        return bb, [p for p in self.parameters() if id(p) not in ids]

    def forward(self, x):                                   # x: B,S,3,H,W
        B, S = x.shape[:2]
        out = self.enc(x.flatten(0, 1))
        h, aux = (out if self.is_moe else (out, x.new_zeros(())))
        h = h.float().view(B, S, -1) + self.pos
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1).softmax(1)   # B,S
        z = (a.unsqueeze(-1) * h).sum(1)
        return self.cls(self.drop(z)), aux, a


class SubjDS(Dataset):
    def __init__(self, subjects, files, labels, tf):
        self.items = [(sorted(files[s]), labels[s], s) for s in subjects]; self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        paths, y, _ = self.items[i]
        return torch.stack([self.tf(Image.open(p).convert("RGB")) for p in paths]), y


# ------------------------------------------------------------------ helpers
def param_groups(model, arch, R):
    if hasattr(model, "group_params"):
        bb, new = model.group_params()
    elif FAMILY[arch] != "scratch":
        hk = ("head", "fc", "classifier")
        bb = [p for n, p in model.named_parameters() if not n.startswith(hk)]
        new = [p for n, p in model.named_parameters() if n.startswith(hk)]
    else:
        bb, new = [], list(model.parameters())
    if FAMILY[arch] == "scratch":
        new, bb = new + bb, []
    return [{"params": new, "lr": R["lr_head"]}] + ([{"params": bb, "lr": R["lr_bb"]}] if bb else [])


def scheduler(opt, steps_ep, R):
    total = steps_ep * R["max_epochs"]; warm = steps_ep * R["warmup"]
    lam = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    return torch.optim.lr_scheduler.LambdaLR(opt, lam)


def f1_present(y, pred):
    return float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0))


def subject_summary(ys, ps, pred=None):
    pred = ps.argmax(1) if pred is None else pred
    out = {"f1_macro": float(f1_score(ys, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
           "balanced_accuracy": float(balanced_accuracy_score(ys, pred))}
    if len(np.unique(ys)) == 3:
        out["auc_cdr0_vs_rest"] = float(roc_auc_score(ys > 0, 1 - ps[:, 0]))
    return out


@torch.no_grad()
def infer_slices(model, loader, device, head, is_moe):
    model.eval(); P, Q, Y = [], [], []
    for x, y in loader:
        with autocast("cuda", enabled=device.type == "cuda"):
            out = model(x.to(device), return_aux=False) if (is_moe or head == "ordinal") else model(x.to(device))
        if head == "ordinal":
            p, q = coral_probs(out); Q.append(q.cpu().numpy())
        else:
            p = torch.softmax(out.float(), -1)
        P.append(p.float().cpu().numpy()); Y.append(y.numpy())
    P, Y = np.concatenate(P), np.concatenate(Y)
    pred = (np.concatenate(Q) > 0.5).sum(1) if head == "ordinal" else P.argmax(1)
    return Y, P, pred, (np.concatenate(Q) if Q else None)


@torch.no_grad()
def infer_subjects(model, loader, device):
    model.eval(); P, Y, A = [], [], []
    for x, y in loader:
        with autocast("cuda", enabled=device.type == "cuda"):
            logit, _, a = model(x.to(device))
        P.append(torch.softmax(logit.float(), -1).cpu().numpy()); Y.append(y.numpy()); A.append(a.float().cpu().numpy())
    return np.concatenate(Y), np.concatenate(P), np.concatenate(A)


# ------------------------------------------------------------------ main run
def cohort(data="t88m"):
    """primary cohort; data='t88ours': the same 198 participants and slice band, re-processed from the raw scans with
    src/prep_t88_ours.py (the pipeline used for the external OASIS-2 cohort)"""
    subjects, files, labels = cohort_subjects("t88m", "age60")
    if data == "t88ours":
        import glob as _g
        files = {s: sorted(_g.glob(os.path.join(HERE, "data", "oasis1_ours", "masked", f"{s}_z*.png"))) for s in subjects}
        assert all(len(v) == 27 for v in files.values()), "oasis1_ours incomplete"
    return subjects, files, labels


def run(arch, fold=0, split="cv", head="nominal", mil=False, seed_rep=0, workers=6, aux_w=0.01, acc_steps=4,
        group=None, data="t88m"):
    subjects, files, labels = cohort(data)
    if split == "cv":
        tr, va, te = fold_split(subjects, labels, fold); seed = fold + 1000 * seed_rep
    else:
        tr, va, te = full_split(subjects, labels, seed=seed_rep); seed = 7000 + 1000 * seed_rep
    seed_all(seed)
    R = dict(RECIPES[FAMILY[arch]])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    group = group or ("mil" if mil else head) + ("_full" if split == "full" else "") + ("_ours" if data == "t88ours" else "")
    out_dir = os.path.join(OUT_ROOT, group); os.makedirs(out_dir, exist_ok=True)
    tag = f"{arch}" + (f"_f{fold}" if split == "cv" else "_full") + (f"_s{seed_rep}" if seed_rep else "")
    tf_tr, tf_ev = transforms()
    ytr = [labels[s] for s in tr] if mil else [labels[s] for s in tr for _ in files[s]]
    w = class_weights(ytr).to(device)

    if mil:
        model = MILNet(arch); is_moe = model.is_moe
        mk = lambda ss, tf, sh: DataLoader(SubjDS(ss, files, labels, tf), batch_size=1 if sh else 2, shuffle=sh,
                                           num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
                                           generator=torch.Generator().manual_seed(seed) if sh else None)
        L = {"train": mk(tr, tf_tr, True), "val": mk(va, tf_ev, False), "test": mk(te, tf_ev, False) if te else None}
        steps_ep = math.ceil(len(tr) / acc_steps)
    else:
        model, is_moe, _ = build_arch(arch, 1 if head == "ordinal" else 3)
        if head == "ordinal":
            model = Coral(model, is_moe)
        items = {k: [(p, labels[s]) for s in ss for p in files[s]] for k, ss in (("train", tr), ("val", va), ("test", te))}
        random.Random(seed).shuffle(items["train"])
        mk = lambda it, tf, sh: DataLoader(ImgDS(it, CLASSES, tf), batch_size=BATCH[arch], shuffle=sh, drop_last=sh,
                                           num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
                                           generator=torch.Generator().manual_seed(seed) if sh else None)
        L = {"train": mk(items["train"], tf_tr, True), "val": mk(items["val"], tf_ev, False),
             "test": mk(items["test"], tf_ev, False) if te else None}
        steps_ep = len(L["train"])
    model.to(device)
    n_par = sum(p.numel() for p in model.parameters())
    groups = param_groups(model, arch, R)
    opt = torch.optim.AdamW(groups, weight_decay=R["wd"]); sch = scheduler(opt, steps_ep, R)
    ce = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    scaler = GradScaler("cuda", enabled=device.type == "cuda")
    print(f"[{group}/{tag}] {R} train/val/test subjects={len(tr)}/{len(va)}/{len(te)} params={n_par / 1e6:.2f}M",
          flush=True)

    hist, best, best_state, best_ep, bad = [], -1, None, 0, 0
    t_start = time.time()
    for ep in range(1, R["max_epochs"] + 1):
        model.train(); t0 = time.time(); tot = n = 0.0
        if mil:
            opt.zero_grad(set_to_none=True); k = 0
            for i, (x, y) in enumerate(L["train"]):
                x, y = x.to(device), y.to(device)
                with autocast("cuda", enabled=device.type == "cuda"):
                    logit, aux, _ = model(x)
                    loss = ce(logit.float(), y) + (aux_w * aux if is_moe else 0.0)
                scaler.scale(loss / acc_steps).backward(); k += 1; tot += loss.item(); n += 1
                if k == acc_steps or i == len(L["train"]) - 1:
                    scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad(set_to_none=True); k = 0
            yv, pv, _ = infer_subjects(model, L["val"], device); predv = pv.argmax(1)
        else:
            for x, y in L["train"]:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                with autocast("cuda", enabled=device.type == "cuda"):
                    if head == "ordinal":
                        out = model(x)
                        logit, aux = out if is_moe else (out, 0.0)
                        loss = coral_loss(logit, y, w) + (aux_w * aux if is_moe else 0.0)
                    elif is_moe:
                        logit, aux = model(x); loss = ce(logit.float(), y) + aux_w * aux
                    else:
                        loss = ce(model(x).float(), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sch.step()
                tot += loss.item() * x.size(0); n += x.size(0)
            yv, pv, predv, _ = infer_slices(model, L["val"], device, head, is_moe)
        vf1 = f1_present(yv, predv)
        hist.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_f1_macro": vf1, "sec": round(time.time() - t0, 1)})
        print(f"[{group}/{tag}] ep {ep:02d} loss={hist[-1]['train_loss']:.4f} val_F1={vf1:.4f} {hist[-1]['sec']}s", flush=True)
        if vf1 > best:
            best, best_ep, bad = vf1, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= R["patience"]:
                print(f"[{group}/{tag}] early stop at ep {ep} (best ep {best_ep}, val F1 {best:.4f})", flush=True); break
    model.load_state_dict(best_state)
    if split == "full" or fold == 0:
        torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in best_state.items()},
                   os.path.join(out_dir, f"{tag}_best.pt"))
    res = {"arch": arch, "fold": fold if split == "cv" else None, "split": split, "head": head, "mil": mil,
           "seed_rep": seed_rep, "seed": seed, "data": data, "recipe": R, "batch": None if mil else BATCH[arch],
           "acc_steps": acc_steps if mil else None, "n_params_M": round(n_par / 1e6, 3), "epochs_run": len(hist),
           "best_epoch": best_ep, "best_val_f1": best, "train_sec": round(time.time() - t_start), "history": hist,
           "subjects": {"train": tr, "val": va, "test": te}}
    sv = lambda ss: np.array(ss)
    if mil:
        yv, pv, av = infer_subjects(model, L["val"], device)
        save = {"yv": yv, "pv": pv, "av": av, "subjv": sv(va)}
        if te:
            yt, pt, at = infer_subjects(model, L["test"], device)
            save.update({"y": yt, "p": pt, "att": at, "subj": sv(te)})
            res["test_subject_metrics"] = subject_summary(yt, pt)
    else:
        yv, pv, predv, qv = infer_slices(model, L["val"], device, head, is_moe)
        save = {"yv": yv, "pv": pv, "predv": predv, "subjv": sv([SUBJ_RE.search(os.path.basename(p)).group(1)
                                                                 for p, _ in items["val"]])}
        if qv is not None:
            save["qv"] = qv
        if te:
            yt, pt, predt, qt = infer_slices(model, L["test"], device, head, is_moe)
            subj = [SUBJ_RE.search(os.path.basename(p)).group(1) for p, _ in items["test"]]
            save.update({"y": yt, "p": pt, "pred": predt, "subj": sv(subj),
                         "path": sv([os.path.basename(p) for p, _ in items["test"]])})
            if qt is not None:
                save["q"] = qt
            res["test_slice_f1"] = float(f1_score(yt, predt, labels=[0, 1, 2], average="macro", zero_division=0))
    np.savez_compressed(os.path.join(out_dir, f"{tag}_preds.npz"), **save)
    json.dump(res, open(os.path.join(out_dir, f"{tag}_results.json"), "w"), indent=2, default=float)
    print(f"[{group}/{tag}] done {json.dumps({k: res[k] for k in res if k.startswith('test_')})}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--split", choices=["cv", "full"], default="cv")
    ap.add_argument("--head", choices=["nominal", "ordinal"], default="nominal")
    ap.add_argument("--mil", action="store_true")
    ap.add_argument("--seed_rep", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--data", choices=["t88m", "t88ours"], default="t88m")
    a = ap.parse_args()
    run(a.arch, a.fold, a.split, a.head, a.mil, a.seed_rep, a.workers, data=a.data)
