# -*- coding: utf-8 -*-
"""Round-5 reproducibility package (M11). Writes repro/:
  requirements-lock.txt   exact versions used for every reported number (python 3.10.11, CUDA 13.0 wheels)
  config.json             training recipes, batch sizes, model / weight identifiers, preprocessing, augmentation,
                          normalisation, class-weight formula, seeds, bootstrap settings
  fold_manifest.csv       subject, label, age, sex, partition (train / val / test) for every fold of repeat 0 and 1
  slice_manifest.csv      every primary slice file: subject, z, label (no image data; OASIS terms)
  nested_manifest.csv     inner partitions of the nested two-stage evaluation
  orientation figure      figures/r5_orientation.png (axial band slices with anterior/posterior labels and a
                          mid-sagittal reformat of the 27-slice band)
Run:  python src/repro_r5.py"""
import os, sys, json, csv, glob
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from data_cv import cohort_subjects, fold_split, nested_split, demographics, CLASSES, K_KAG
from train_subject import RECIPES, FAMILY, BATCH
from backbones import TIMM_NAMES
import train_cv  # noqa: F401  (registers the control / regularised architectures in FAMILY and BATCH)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RP = os.path.join(HERE, "repro")
LOCK = """python==3.10.11
torch==2.12.0+cu130
torchvision==0.27.0+cu130
timm==1.0.27
numpy==2.2.6
scipy==1.15.3
scikit-learn==1.7.2
pandas==2.3.3
statsmodels==0.14.6
matplotlib==3.10.8
pillow==12.0.0
einops==0.8.2
openpyxl==3.1.5
python-docx==1.2.0
# GPU: NVIDIA GeForce RTX 3050 8 GB, driver 591.86; Windows 11; mixed precision (torch.amp) for training
"""
WEIGHTS = {"vit": "timm/vit_small_patch16_224.augreg_in21k_ft_in1k", "swin": "timm/swin_tiny_patch4_window7_224.ms_in1k",
           "maxvit": "timm/maxvit_tiny_tf_224.in1k", "resnet": "timm/resnet50.a1_in1k",
           "efficientnet": "timm/efficientnet_b0.ra_in1k", "densenet": "timm/densenet121.ra_in1k",
           "hybrid / controls": "timm/swin_tiny_patch4_window7_224.ms_in1k (features_only, out_indices=(2,): stages 1-3)",
           "vit_tiny_conv": "timm vit_tiny_patch16_224, random init, patch embedding replaced by conv stem",
           "ghmoe, ghmoe_conv, simplecnn": "random init"}


def config():
    return {
        "recipes": RECIPES, "family": FAMILY, "batch": BATCH, "timm_names": TIMM_NAMES, "pretrained_weights": WEIGHTS,
        "optimizer": "AdamW, two parameter groups: newly initialised parameters at lr_head, pretrained backbone at lr_bb; "
                     "for the Hybrid and its controls *all* non-backbone parameters (projection, positional embedding, "
                     "monitor, GH-MoE / dense blocks, head) use lr_head = 3e-4; linear warm-up then cosine decay per step; "
                     "gradient clipping at norm 1.0; no gradient accumulation; mixed precision",
        "regularised_variants": "layer-wise LR decay 0.75 over Swin stages, patch embedding and stage 1 frozen, drop-path 0.2",
        "loss": "cross-entropy with class weights w_c = n_train / (3 * n_train,c) computed on the training slices of each "
                "fold, label smoothing 0.05; MoE models add 0.01 x auxiliary load-balancing loss (token-normalised, "
                "mean over blocks)",
        "early_stopping": "validation slice macro F1 over the classes present in validation; patience 6 (8 for scratch)",
        "input": {"source": "OASIS-1 PROCESSED/MPRAGE/T88_111/*_t88_masked_gfc.img (skull-stripped) and *_t88_gfc.img "
                            "(unmasked), FSL_SEG/*_fseg.img; Analyze 7.5, big-endian int16, 176 x 208 x 176, read in "
                            "Fortran (x-fastest) order",
                  "slices": "axial planes z = 48..100 step 2 of the atlas grid (27 per subject); slice = rot90(volume[:, :, z]) "
                            "(counter-clockwise, anterior up); no other flips or reorientation",
                  "intensity": "divide by the subject's 99.5th percentile of brain voxels (masked image), clip to [0, 255], "
                               "8-bit PNG (208 rows x 176 columns); the same scale is applied to the unmasked image",
                  "network_input": "pad to 208 x 208 (zeros, centred), resize to 224 x 224 (bilinear), grey replicated to "
                                   "3 channels, normalise (x - 0.5) / 0.5 for every model (not the ImageNet mean / std)",
                  "masks_for_xai": "same padding, nearest-neighbour resize"},
        "augmentation": "train only: resize to 240 x 240, random 224 x 224 crop, horizontal flip p = 0.5, colour jitter "
                        "brightness 0.1 and contrast 0.1 (uniform factors in [0.9, 1.1]); evaluation: resize only",
        "seeds": {"training": "seed = 100 * repeat + fold (+ 1000 * seed_rep for seed repeats); python, numpy, torch",
                  "folds": "StratifiedKFold(5, shuffle=True, random_state=1000 + repeat)",
                  "validation": "random.Random(10 * repeat + fold), 15 % of each class of the outer-training subjects",
                  "nested_inner": "StratifiedKFold(3, shuffle=True, random_state=2000 + 10 * repeat + fold)"},
        "community_slices_per_subject": K_KAG,
        "bootstrap": {"replicates": 10000, "resampling": "subjects with replacement within class; all 27 slices of a drawn "
                      "subject kept; the same replicates for every model (paired)", "interval": "percentile",
                      "p_value": "2 x min((1 + #{d* <= 0}) / (B + 1), (1 + #{d* >= 0}) / (B + 1)), capped at 1",
                      "tost": "max((1 + #{d* <= -m}) / (B + 1), (1 + #{d* >= m}) / (B + 1))",
                      "monte_carlo_check": "bootstrap seeds 0-4"}}


def manifests():
    demo = demographics()
    subj, files, lab = cohort_subjects("t88m", "age60")
    with open(os.path.join(RP, "fold_manifest.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["repeat", "fold", "subject", "label", "cdr", "age", "sex", "partition"])
        for rep in (0, 1):
            for fo in range(5):
                tr, va, te = fold_split(subj, lab, fo, repeat=rep)
                for part, ss in (("train", tr), ("val", va), ("test", te)):
                    for s in ss:
                        w.writerow([rep, fo, s, CLASSES[lab[s]], demo.loc[s, "CDR"], demo.loc[s, "Age"], demo.loc[s, "M/F"], part])
    with open(os.path.join(RP, "nested_manifest.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["outer_fold", "inner_fold", "subject", "partition"])
        for fo in range(5):
            for i in range(3):
                a, b, c = nested_split(subj, lab, fo, i)
                for part, ss in (("inner_train", a), ("inner_val", b), ("inner_test", c)):
                    for s in ss:
                        w.writerow([fo, i, s, part])
    with open(os.path.join(RP, "slice_manifest.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "subject", "z", "label"])
        for s in subj:
            for p in files[s]:
                b = os.path.basename(p); w.writerow([b, s, int(b[-7:-4]), CLASSES[lab[s]]])
    return len(subj), sum(len(v) for v in files.values())


def orientation_figure():
    s = "OAS1_0003"
    zs = list(range(48, 101, 2))
    vol = np.stack([np.asarray(Image.open(os.path.join(HERE, f"data/oasis_t88/masked/{s}_z{z:03d}.png"))) for z in zs])
    fig, ax = plt.subplots(1, 5, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.4]})
    for a, z in zip(ax[:4], (48, 66, 84, 100)):
        a.imshow(vol[zs.index(z)], cmap="gray"); a.set_title(f"axial z = {z}", fontsize=11)
        a.text(88, 6, "anterior", color="yellow", ha="center", va="top", fontsize=9)
        a.text(88, 202, "posterior", color="yellow", ha="center", va="bottom", fontsize=9)
        a.set_xlabel("array column (x index, 0-175)", fontsize=8); a.set_xticks([]); a.set_yticks([])
    sag = vol[:, :, 88]                                   # mid-sagittal column through the band (rows = y, 2 mm in z)
    ax[4].imshow(np.repeat(sag, 2, 0)[::-1], cmap="gray", aspect="auto", extent=[0, 208, 48, 101])
    ax[4].set_title("mid-sagittal reformat of the band (column 88)", fontsize=10)
    ax[4].set_xlabel("anterior  ←  image row  →  posterior", fontsize=9); ax[4].set_ylabel("atlas z (superior ↑)", fontsize=9)
    for z in (48, 66, 84, 100):
        ax[4].axhline(z + 0.5, color="red", lw=0.6)
    fig.suptitle(f"Slice extraction for {s}: slice = rot90(volume[:, :, z]) of the T88 Analyze image; no left-right flip "
                 "(the left-right convention was not verified against a fiducial and horizontal flips are used in "
                 "training)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figures", "r5_orientation.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(RP, exist_ok=True)
    open(os.path.join(RP, "requirements-lock.txt"), "w").write(LOCK)
    json.dump(config(), open(os.path.join(RP, "config.json"), "w"), indent=1, default=str)
    print("subjects, slices:", manifests())
    orientation_figure(); print("ok")
