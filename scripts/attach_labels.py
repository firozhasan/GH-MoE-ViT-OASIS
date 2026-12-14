# -*- coding: utf-8 -*-
"""Restore the CDR class labels removed from the shared prediction files.
The OASIS data-use terms do not allow redistribution of OASIS data, so the public prediction files of the primary
(OASIS-1) and external (OASIS-2) analyses carry participant identifiers and model outputs only. After downloading the
OASIS spreadsheets under the OASIS terms, place them in data/meta/ and run
    python scripts/attach_labels.py
which writes y (and yv for validation outputs) back into every prediction file that has 'labels_removed' set:
CDR 0 -> 0, CDR 0.5 -> 1, CDR >= 1 -> 2 (OASIS-1: oasis_cross-sectional.xlsx; OASIS-2: first visit in
oasis_longitudinal_demographics.xlsx). Community slice-set files keep their folder labels and are not touched."""
import os, glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cdr_label(c):
    return 0 if c == 0 else (1 if c == 0.5 else 2)


def labels():
    d1 = pd.read_excel(os.path.join(HERE, "data", "meta", "oasis_cross-sectional.xlsx"))
    d1 = d1[d1["ID"].str.endswith("_MR1")].dropna(subset=["CDR"])
    lab = {i[:9]: cdr_label(c) for i, c in zip(d1["ID"], d1["CDR"])}
    d2 = pd.read_excel(os.path.join(HERE, "data", "meta", "oasis_longitudinal_demographics.xlsx"))
    d2 = d2[d2["Visit"] == 1].dropna(subset=["CDR"])
    lab.update({s: cdr_label(c) for s, c in zip(d2["Subject ID"], d2["CDR"])})
    return lab


def main():
    lab = labels(); n = 0
    for f in glob.glob(os.path.join(HERE, "results_*", "**", "*.npz"), recursive=True):
        z = dict(np.load(f, allow_pickle=False))
        if "labels_removed" not in z:
            continue
        for s_key, y_key in (("subj", "y"), ("subjv", "yv")):
            if s_key in z:
                z[y_key] = np.array([lab[str(s)[:9]] for s in z[s_key]], dtype=np.int64)
        z.pop("labels_removed"); np.savez_compressed(f, **z); n += 1
    print(f"labels attached to {n} files")


if __name__ == "__main__":
    main()
