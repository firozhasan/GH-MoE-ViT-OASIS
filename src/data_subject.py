# -*- coding: utf-8 -*-
"""Subject-isolated OASIS-1 loaders (revision protocol).

Every slice file is named  OAS1_<subject>_MR<session>_mpr-<k>_<slice>.jpg .
Subjects (not slices) are partitioned 70/15/15 *within each class*, so that every
slice of a subject -- all sessions, all repeated MPRAGE acquisitions, all slice
positions -- lands in exactly one of train / val / test.  Slice caps are then
applied *inside* each split, so the cap can never move a subject across splits.

ModerateDemented contains only two subjects in OASIS-1 (OAS1_0308, OAS1_0351);
one is placed in train and the other in test, alternating with the seed, and the
validation split therefore contains no Moderate subject (documented in the paper).
"""
import os, re, random
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import _find_class_dirs, ImgDS
import torchvision.transforms as T

SUBJ_RE = re.compile(r"(OAS1_\d{4})")


def subject_of(path):
    m = SUBJ_RE.search(os.path.basename(path))
    if not m:
        raise ValueError(f"cannot parse subject id from {path}")
    return m.group(1)


def split_subjects(subjects, seed, frac=(0.70, 0.15, 0.15)):
    """deterministic per-class subject split; returns (train, val, test) lists."""
    subjects = sorted(subjects)
    n = len(subjects)
    if n == 1:
        return subjects, [], []
    if n == 2:                                   # Moderate: alternate the held-out subject
        te = [subjects[seed % 2]]
        return [s for s in subjects if s not in te], [], te
    rng = random.Random(1000 + seed)
    rng.shuffle(subjects)
    n_te = max(1, int(round(frac[2] * n)))
    n_va = max(1, int(round(frac[1] * n)))
    n_tr = n - n_te - n_va
    return subjects[:n_tr], subjects[n_tr:n_tr + n_va], subjects[n_tr + n_va:]


def build_subject_split(root, seed=0, caps=(1400, 300, 300)):
    """returns classes, dict split -> list[(path, label)], and a split manifest."""
    cls_map = _find_class_dirs(root)
    classes = sorted(cls_map)
    rng = random.Random(seed)
    items = {"train": [], "val": [], "test": []}
    manifest = {"seed": seed, "caps": list(caps), "classes": classes, "per_class": {}}
    for ci, c in enumerate(classes):
        by_subj = defaultdict(list)
        for p in cls_map[c]:
            by_subj[subject_of(p)].append(p)
        tr, va, te = split_subjects(list(by_subj), seed)
        info = {}
        for split, subj, cap in (("train", tr, caps[0]), ("val", va, caps[1]), ("test", te, caps[2])):
            files = sorted(p for s in subj for p in by_subj[s])
            rng.shuffle(files)
            if cap:
                files = files[:cap]
            items[split] += [(p, ci) for p in files]
            info[split] = {"n_subjects": len(subj), "n_slices": len(files), "subjects": sorted(subj)}
        manifest["per_class"][c] = info
    # leakage guard: no subject may appear in two splits
    s = {k: {subject_of(p) for p, _ in v} for k, v in items.items()}
    assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"]), \
        "subject leakage between splits"
    manifest["n_subjects"] = {k: len(v) for k, v in s.items()}
    random.Random(seed + 7).shuffle(items["train"])
    return classes, items, manifest


def build_slice_split(root, seed=0, caps=(1400, 300, 300), frac=(0.70, 0.15, 0.15)):
    """controlled leakage experiment: the same per-class 70/15/15 proportions and caps, but slices (not
    subjects) are shuffled and split, so slices of one subject end up in several splits."""
    cls_map = _find_class_dirs(root)
    classes = sorted(cls_map)
    rng = random.Random(1000 + seed)
    items = {"train": [], "val": [], "test": []}
    manifest = {"seed": seed, "caps": list(caps), "classes": classes, "split": "slice", "per_class": {}}
    for ci, c in enumerate(classes):
        files = sorted(cls_map[c]); rng.shuffle(files)
        n_te = int(round(frac[2] * len(files))); n_va = int(round(frac[1] * len(files)))
        parts = {"train": files[:len(files) - n_te - n_va], "val": files[len(files) - n_te - n_va:len(files) - n_te],
                 "test": files[len(files) - n_te:]}
        info = {}
        for (split, fl), cap in zip(parts.items(), caps):
            fl = fl[:cap]; items[split] += [(p, ci) for p in fl]
            info[split] = {"n_subjects": len({subject_of(p) for p in fl}), "n_slices": len(fl),
                           "subjects": sorted({subject_of(p) for p in fl})}
        manifest["per_class"][c] = info
    s = {k: {subject_of(p) for p, _ in v} for k, v in items.items()}
    manifest["n_subjects"] = {k: len(v) for k, v in s.items()}
    manifest["test_subjects_also_in_train"] = len(s["test"] & s["train"])
    random.Random(seed + 7).shuffle(items["train"])
    return classes, items, manifest


def build_subject_loaders(root, img_size=224, batch=32, workers=0, seed=0, caps=(1400, 300, 300), split="subject"):
    classes, items, manifest = (build_subject_split if split == "subject" else build_slice_split)(root, seed, caps)
    mean, std = [0.5] * 3, [0.5] * 3
    tf_tr = T.Compose([T.Resize((img_size + 16, img_size + 16)), T.RandomCrop(img_size),
                       T.RandomHorizontalFlip(), T.ColorJitter(0.1, 0.1, 0.1),
                       T.ToTensor(), T.Normalize(mean, std)])
    tf_ev = T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(mean, std)])
    dl = lambda it, tf, sh: DataLoader(ImgDS(it, classes, tf), batch_size=batch, shuffle=sh,
                                       num_workers=workers, pin_memory=True, drop_last=sh,
                                       persistent_workers=workers > 0)
    ytr = np.array([y for _, y in items["train"]])
    w = len(ytr) / (len(classes) * np.bincount(ytr, minlength=len(classes)).clip(1))
    return {
        "classes": classes, "manifest": manifest,
        "class_weights": torch.tensor(w, dtype=torch.float32),
        "items": items,
        "n_train": len(items["train"]), "n_val": len(items["val"]), "n_test": len(items["test"]),
        "train": dl(items["train"], tf_tr, True),
        "val": dl(items["val"], tf_ev, False),
        "test": dl(items["test"], tf_ev, False),
    }


if __name__ == "__main__":
    import json, sys
    root = sys.argv[1] if len(sys.argv) > 1 else "data/oasis"
    for sd in range(3):
        cl, it, man = build_subject_split(root, sd)
        print(sd, json.dumps({c: {k: (v["n_subjects"], v["n_slices"]) for k, v in d.items()}
                              for c, d in man["per_class"].items()}), man["n_subjects"])
