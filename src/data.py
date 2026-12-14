# -*- coding: utf-8 -*-
"""Dataset loading for the two ImageFolder-style benchmarks (OASIS Alzheimer MRI
slices, PlantVillage). Stratified train/val/test split with optional per-class
cap to keep a single-GPU run tractable."""
import os, glob, random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

IMExt = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG")


def _find_class_dirs(root):
    """return {class_name: [paths]} searching one or two levels down."""
    cand = [root] + [d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d)]
    best, best_n = {}, 0
    for base in cand:
        classes = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
        m = {}
        for c in classes:
            cdir = os.path.join(base, c)
            has_subdir = any(os.path.isdir(os.path.join(cdir, x)) for x in os.listdir(cdir))
            if has_subdir:
                continue                                    # not a leaf class dir
            files = [os.path.join(cdir, x) for x in os.listdir(cdir) if x.endswith(IMExt)]
            if files:
                m[c] = files
        n = sum(len(v) for v in m.values())
        if len(m) >= 2 and n > best_n:
            best, best_n = m, n
    return best


class ImgDS(Dataset):
    def __init__(self, items, classes, tf, gray_to_rgb=True):
        self.items, self.classes, self.tf, self.g2rgb = items, classes, tf, gray_to_rgb

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        img = Image.open(path)
        img = img.convert("RGB") if self.g2rgb else img.convert("L")
        return self.tf(img), y


def build_loaders(root, img_size=128, per_class_cap=4000, batch=64, workers=4,
                  splits=(0.7, 0.15, 0.15), seed=0):
    rng = random.Random(seed)
    cls_map = _find_class_dirs(root)
    if not cls_map:
        raise RuntimeError(f"no ImageFolder-style classes under {root}")
    classes = sorted(cls_map)
    tr_items, va_items, te_items = [], [], []
    counts = {}
    for ci, c in enumerate(classes):
        files = cls_map[c][:]
        rng.shuffle(files)
        if per_class_cap:
            files = files[:per_class_cap]
        n = len(files); a = int(splits[0] * n); b = a + int(splits[1] * n)
        tr_items += [(p, ci) for p in files[:a]]
        va_items += [(p, ci) for p in files[a:b]]
        te_items += [(p, ci) for p in files[b:]]
        counts[c] = n
    rng.shuffle(tr_items)

    mean, std = [0.5] * 3, [0.5] * 3
    tf_tr = T.Compose([T.Resize((img_size + 16, img_size + 16)), T.RandomCrop(img_size),
                       T.RandomHorizontalFlip(), T.ColorJitter(0.1, 0.1, 0.1),
                       T.ToTensor(), T.Normalize(mean, std)])
    tf_ev = T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(mean, std)])

    dl = lambda items, tf, sh: DataLoader(
        ImgDS(items, classes, tf), batch_size=batch, shuffle=sh, num_workers=workers,
        pin_memory=True, drop_last=sh, persistent_workers=workers > 0)

    # class weights for imbalanced losses
    ytr = np.array([y for _, y in tr_items])
    w = len(ytr) / (len(classes) * np.bincount(ytr, minlength=len(classes)).clip(1))
    return {
        "classes": classes, "counts": counts,
        "class_weights": torch.tensor(w, dtype=torch.float32),
        "n_train": len(tr_items), "n_val": len(va_items), "n_test": len(te_items),
        "train": dl(tr_items, tf_tr, True),
        "val": dl(va_items, tf_ev, False),
        "test": dl(te_items, tf_ev, False),
    }
