# -*- coding: utf-8 -*-
"""Subject-level stratified K-fold loaders for the second revision.

Datasets
  t88m / t88u : official OASIS-1 release, atlas-registered (T88) skull-stripped (m) or unmasked (u) images,
                axial band z = 48..100 step 2 (27 slices per subject; src/prep_oasis_official.py)
  kag         : the community 224x224 slice set (Kaggle sohamkatlariwala/oasis-alzheimer-preprocessed-224x224);
                K_KAG slices are drawn per subject once (fixed seed), so every subject carries equal weight
Cohorts
  age60 : age >= 60 and a recorded CDR (age-matched, CDR-labelled)          -- primary
  all   : every subject; subjects without a CDR (all aged < 60) count as CDR 0, which is how the community
          slice set labels them (used only to measure the age confound)
Labels (three classes, trained directly): 0 = CDR 0, 1 = CDR 0.5, 2 = CDR >= 1.
Folds are stratified by label at subject level; inside every training fold 15 % of the subjects of each
class are held out for early stopping. No subject is ever in two of train / val / test (asserted)."""
import os, re, glob, random
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
import torchvision.transforms as T
from PIL import Image

from data import ImgDS

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = os.path.join(HERE, "data", "meta", "oasis_cross-sectional.xlsx")
CLASSES = ["CDR0", "CDR0.5", "CDR1+"]
K_KAG = 24
SUBJ_RE = re.compile(r"(OAS1_\d{4})")
KAG_LABEL = {"NonDemented": 0, "VeryMildDemented": 1, "MildDemented": 2, "ModerateDemented": 2}


def demographics():
    d = pd.read_excel(META)
    d = d[d["ID"].str.endswith("_MR1")].copy()
    d["subj"] = d["ID"].str[:9]
    return d.set_index("subj")[["M/F", "Age", "CDR", "MMSE", "eTIV", "nWBV"]]


def cdr_label(cdr):
    return 0 if cdr == 0 else (1 if cdr == 0.5 else 2)


def subject_files(dataset):
    """-> {subject: [paths]}, {subject: label}"""
    files, lab = defaultdict(list), {}
    if dataset in ("t88m", "t88u"):
        demo = demographics()
        for p in sorted(glob.glob(os.path.join(HERE, "data", "oasis_t88", "masked" if dataset == "t88m" else "unmasked", "*.png"))):
            files[SUBJ_RE.search(os.path.basename(p)).group(1)].append(p)
        for s in files:
            c = demo.loc[s, "CDR"]
            lab[s] = 0 if pd.isna(c) else cdr_label(c)
    elif dataset == "kag":
        for c, y in KAG_LABEL.items():
            for p in sorted(glob.glob(os.path.join(HERE, "data", "oasis", c, "*.jpg"))):
                s = SUBJ_RE.search(os.path.basename(p)).group(1)
                files[s].append(p); lab[s] = y
        for s in files:                                   # equal weight per subject: K_KAG slices, fixed draw
            files[s] = sorted(random.Random(int(s[5:])).sample(files[s], min(K_KAG, len(files[s]))))
    else:
        raise ValueError(dataset)
    return dict(files), lab


def cohort_subjects(dataset, cohort):
    files, lab = subject_files(dataset)
    demo = demographics()
    keep = []
    for s in sorted(files):
        age, cdr = demo.loc[s, "Age"], demo.loc[s, "CDR"]
        if cohort == "age60" and (age < 60 or pd.isna(cdr)):
            continue
        keep.append(s)
    return keep, {s: files[s] for s in keep}, {s: lab[s] for s in keep}


def fold_split(subjects, labels, fold, n_folds=5, repeat=0, val_frac=0.15):
    """-> train, val, test subject lists for one fold of one repeat."""
    S = np.array(subjects); y = np.array([labels[s] for s in subjects])
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=1000 + repeat)
    tr_idx, te_idx = list(skf.split(S, y))[fold]
    rng = random.Random(10 * repeat + fold)
    tr, va = [], []
    for c in np.unique(y):
        cs = sorted(S[tr_idx][y[tr_idx] == c]); rng.shuffle(cs)
        n_va = max(1, int(round(val_frac * len(cs))))
        va += cs[:n_va]; tr += cs[n_va:]
    te = sorted(S[te_idx])
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te)), "subject leakage"
    return sorted(tr), sorted(va), te


class PadSquare:
    def __call__(self, im):
        w, h = im.size; s = max(w, h)
        out = Image.new(im.mode, (s, s)); out.paste(im, ((s - w) // 2, (s - h) // 2))
        return out


def nested_split(subjects, labels, fold, inner, n_inner=3, repeat=0, val_frac=0.15):
    """inner fold `inner` of the outer training set (train + val) of outer fold `fold` -> inner train, inner val,
    inner test. The outer test subjects are never touched (round-5 nested two-stage evaluation, M5)."""
    tr, va, te = fold_split(subjects, labels, fold, repeat=repeat)
    S = np.array(sorted(tr + va)); y = np.array([labels[s] for s in S])
    skf = StratifiedKFold(n_inner, shuffle=True, random_state=2000 + 10 * repeat + fold)
    i_tr, i_te = list(skf.split(S, y))[inner]
    rng = random.Random(3000 + 10 * fold + inner)
    itr, iva = [], []
    for c in np.unique(y):
        cs = sorted(S[i_tr][y[i_tr] == c]); rng.shuffle(cs)
        n_va = max(1, int(round(val_frac * len(cs))))
        iva += cs[:n_va]; itr += cs[n_va:]
    ite = sorted(S[i_te])
    assert not (set(ite) & set(te)) and not (set(itr) & set(te)) and not (set(iva) & set(te)), "outer test touched"
    assert not (set(itr) & set(iva)) and not (set(itr) & set(ite)) and not (set(iva) & set(ite)), "subject leakage"
    return sorted(itr), sorted(iva), ite


def leak_split(subjects, files, labels, fold, condition, seed=0, n_eval=12):
    """round-5 three-class controlled leakage experiment (M7) on an age-restricted cohort.
    The evaluation subjects E are the outer-fold-`fold` test subjects; for each, `n_eval` fixed slices form the
    evaluation set, identical in both conditions. Validation subjects are identical in both conditions.
      isolated : training uses every slice of the non-E training subjects
      leaky    : training additionally contains the remaining slices of every E subject (same session), and the
                 non-E training slices are subsampled per class so that the per-class training-slice budget is
                 exactly the same as in the isolated condition
    -> items dict (train / val / test lists of (path, label)) and a manifest with realised counts."""
    tr, va, te = fold_split(subjects, labels, fold)
    ev, extra = {}, {}
    for s in te:
        fl = sorted(files[s]); random.Random(int(s[5:]) + 77).shuffle(fl)
        ev[s], extra[s] = sorted(fl[:n_eval]), sorted(fl[n_eval:])
    train = [(p, labels[s]) for s in tr for p in files[s]]
    if condition == "leaky":
        rng = random.Random(5000 + 10 * fold + seed)
        new = []
        for c in sorted(set(labels.values())):
            iso_c = [it for it in train if it[1] == c]
            add_c = [(p, c) for s in te if labels[s] == c for p in extra[s]]
            rng.shuffle(iso_c)
            new += iso_c[:len(iso_c) - len(add_c)] + add_c
        train = new
    elif condition != "isolated":
        raise ValueError(condition)
    items = {"train": train, "val": [(p, labels[s]) for s in va for p in files[s]],
             "test": [(p, labels[s]) for s in te for p in ev[s]]}
    ev_set = {p for p, _ in items["test"]}
    assert not (ev_set & {p for p, _ in items["train"]}), "evaluation slice in training"
    subj = lambda it: {SUBJ_RE.search(os.path.basename(p)).group(1) for p, _ in it}
    assert not (subj(items["val"]) & (subj(items["train"]) | subj(items["test"]))), "validation not isolated"
    man = {"condition": condition, "fold": fold, "seed": seed, "n_eval_per_subject": n_eval,
           "subjects": {"train": tr, "val": va, "test": te},
           "train_slices_per_class": {CLASSES[c]: int(sum(y == c for _, y in items["train"])) for c in range(3)},
           "val_slices_per_class": {CLASSES[c]: int(sum(y == c for _, y in items["val"])) for c in range(3)},
           "test_slices_per_class": {CLASSES[c]: int(sum(y == c for _, y in items["test"])) for c in range(3)},
           "train_subjects": len(subj(items["train"])),
           "test_subjects_also_in_train": len(subj(items["test"]) & subj(items["train"]))}
    return items, man


def build_cv_loaders(dataset, cohort, fold, repeat=0, img_size=224, batch=32, workers=0, inner=None, n_inner=3,
                     leak=None, seed=0, shuffle_seed=None):
    subjects, files, lab = cohort_subjects(dataset, cohort)
    extra_man = {}
    if leak is not None:
        items, extra_man = leak_split(subjects, files, lab, fold, leak, seed=seed)
        tr, va, te = (extra_man["subjects"][k] for k in ("train", "val", "test"))
    else:
        tr, va, te = (nested_split(subjects, lab, fold, inner, n_inner, repeat) if inner is not None
                      else fold_split(subjects, lab, fold, repeat=repeat))
        items = {k: [(p, lab[s]) for s in ss for p in files[s]] for k, ss in (("train", tr), ("val", va), ("test", te))}
    random.Random(repeat * 100 + fold if shuffle_seed is None else shuffle_seed).shuffle(items["train"])
    mean, std = [0.5] * 3, [0.5] * 3
    tf_tr = T.Compose([PadSquare(), T.Resize((img_size + 16, img_size + 16)), T.RandomCrop(img_size),
                       T.RandomHorizontalFlip(), T.ColorJitter(0.1, 0.1),
                       T.ToTensor(), T.Normalize(mean, std)])
    tf_ev = T.Compose([PadSquare(), T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(mean, std)])
    dl = lambda it, tf, sh: DataLoader(ImgDS(it, CLASSES, tf), batch_size=batch, shuffle=sh,
                                       num_workers=workers, pin_memory=True, drop_last=sh,
                                       persistent_workers=workers > 0)
    ytr = np.array([y for _, y in items["train"]])
    w = len(ytr) / (len(CLASSES) * np.bincount(ytr, minlength=len(CLASSES)).clip(1))
    demo = demographics()
    manifest = {"dataset": dataset, "cohort": cohort, "fold": fold, "repeat": repeat,
                "subjects": {"train": tr, "val": va, "test": te},
                "n_subjects": {k: {c: int(sum(lab[s] == i for s in ss)) for i, c in enumerate(CLASSES)}
                               for k, ss in (("train", tr), ("val", va), ("test", te))},
                "age_mean": {k: float(demo.loc[ss, "Age"].mean()) for k, ss in (("train", tr), ("val", va), ("test", te))},
                "inner": inner, **extra_man}
    return {"classes": CLASSES, "manifest": manifest, "items": items,
            "class_weights": torch.tensor(w, dtype=torch.float32),
            "n_train": len(items["train"]), "n_val": len(items["val"]), "n_test": len(items["test"]),
            "train": dl(items["train"], tf_tr, True), "val": dl(items["val"], tf_ev, False),
            "test": dl(items["test"], tf_ev, False)}


if __name__ == "__main__":
    import sys
    ds = sys.argv[1] if len(sys.argv) > 1 else "kag"
    for co in ("all", "age60"):
        subj, files, lab = cohort_subjects(ds, co)
        print(ds, co, len(subj), np.bincount([lab[s] for s in subj]), "slices", sum(len(v) for v in files.values()))
        for f in range(5):
            tr, va, te = fold_split(subj, lab, f)
            print("  fold", f, len(tr), len(va), len(te), np.bincount([lab[s] for s in te]))
