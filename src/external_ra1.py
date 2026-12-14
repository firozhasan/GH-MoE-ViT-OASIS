# -*- coding: utf-8 -*-
"""External and pipeline-shift inference (GPU job; Reviewer 2.7). Writes predictions only; analysis in
src/analyze_external_ra1.py.
  external   every full-cohort model (results_ra1/*_full*/<arch>_full[_s<k>]_best.pt), trained on all 198 primary
             participants, applied to the OASIS-2 first visits processed with src/prep_t88_ours.py
  pipeline   the fold-0 checkpoints of the primary analysis (results_cv/t88m_age60/<arch>_f0_best.pt) applied to their
             own 40 held-out fold-0 subjects re-processed from the raw scans with the same pipeline as OASIS-2:
             the same model and the same participants under the official and the re-implemented preprocessing
  overlap    the seed-0 nominal full-cohort models applied to the OASIS-2 participants that the overlap check matched
             to OASIS-1 primary-cohort participants (seen in training): what an unchecked "external" test would report
Output: results_ra1/external/<group>__<tag>__<set>.npz (y, p, subj, path [, q, pred, att])"""
import os, sys, glob, re, json
import numpy as np
import pandas as pd
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from backbones import build_arch
from data import ImgDS
from data_cv import CLASSES, cdr_label, fold_split, cohort_subjects
import train_ra1 as T

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "results_ra1", "external")
RX = re.compile(r"(OAS[12]_\d{4})")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def oasis2_items(which="independent"):
    """first visits of OASIS-2; which = 'independent' (participants not matched to OASIS-1, the external set) or
    'overlap' (participants matched to an OASIS-1 primary-cohort participant: leakage demonstration only)"""
    d = pd.read_excel(os.path.join(HERE, "data", "meta", "oasis_longitudinal_demographics.xlsx"))
    v1 = d[d["Visit"] == 1].set_index("Subject ID")
    excl = set()
    fx = os.path.join(HERE, "results_ra1", "oasis2_overlap.json")
    if os.path.exists(fx):
        excl = set(json.load(open(fx))["exclude"])
    files, lab = {}, {}
    for s in v1.index:
        fl = sorted(glob.glob(os.path.join(HERE, "data", "oasis2_t88", "masked", f"{s}_z*.png")))
        if len(fl) == 27 and ((s in excl) == (which == "overlap")) and not pd.isna(v1.loc[s, "CDR"]):
            files[s] = fl; lab[s] = cdr_label(v1.loc[s, "CDR"])
    return files, lab


def oasis1_ours_items(subjects):
    _, _, lab = cohort_subjects("t88m", "age60")
    files = {s: sorted(glob.glob(os.path.join(HERE, "data", "oasis1_ours", "masked", f"{s}_z*.png"))) for s in subjects}
    return {s: f for s, f in files.items() if len(f) == 27}, lab


def load_model(ckpt, arch, kind):
    if kind == "mil":
        m = T.MILNet(arch); is_moe = m.is_moe
    elif kind == "ordinal":
        base, is_moe, _ = build_arch(arch, 1); m = T.Coral(base, is_moe)
    else:
        m, is_moe, _ = build_arch(arch, 3)
    sd = torch.load(ckpt, map_location="cpu")
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return m.to(dev).eval(), is_moe


@torch.no_grad()
def predict(m, is_moe, kind, files, lab):
    _, tf_ev = T.transforms()
    if kind == "mil":
        S = sorted(files); dl = DataLoader(T.SubjDS(S, files, lab, tf_ev), batch_size=2, num_workers=6)
        y, p, a = T.infer_subjects(m, dl, dev)
        return {"y": y, "p": p, "att": a, "subj": np.array(S)}
    items = [(p, lab[s]) for s in sorted(files) for p in files[s]]
    dl = DataLoader(ImgDS(items, CLASSES, tf_ev), batch_size=64, num_workers=6)
    y, p, pred, q = T.infer_slices(m, dl, dev, "ordinal" if kind == "ordinal" else "nominal", is_moe)
    out = {"y": y, "p": p, "pred": pred, "subj": np.array([RX.search(os.path.basename(x)).group(1) for x, _ in items]),
           "path": np.array([os.path.basename(x) for x, _ in items])}
    if q is not None:
        out["q"] = q
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    f2, l2 = oasis2_items()
    print("OASIS-2 subjects:", len(f2), np.bincount(list(l2.values()), minlength=3).tolist(), flush=True)
    f2o, l2o = oasis2_items("overlap")
    print("OASIS-2 overlapping subjects:", len(f2o), np.bincount(list(l2o.values()), minlength=3).tolist(), flush=True)
    jobs = []
    for d in sorted(glob.glob(os.path.join(HERE, "results_ra1", "*_full*"))):
        grp = os.path.basename(d)
        if grp.startswith("vol3d"):                                 # 3-D CNN: src/train_vol3d.py --external
            continue
        kind = "mil" if grp.startswith("mil") else ("ordinal" if grp.startswith("ordinal") else "nominal")
        for ck in sorted(glob.glob(os.path.join(d, "*_full*_best.pt"))):
            tag = os.path.basename(ck)[:-8]; arch = tag.split("_full")[0]
            jobs.append((ck, arch, kind, grp, tag, "oasis2", f2, l2))
            if grp == "nominal_full" and tag.endswith("_full"):     # seed-0 nominal models: leakage demonstration
                jobs.append((ck, arch, kind, grp, tag, "oasis2overlap", f2o, l2o))
    # pipeline shift on the fold-0 held-out subjects (official-trained fold-0 checkpoints)
    subj, _, lab1 = cohort_subjects("t88m", "age60"); _, _, te = fold_split(subj, lab1, 0)
    f1o, l1o = oasis1_ours_items(te)
    if len(f1o) == len(te):
        for ck in sorted(glob.glob(os.path.join(HERE, "results_cv", "t88m_age60", "*_f0_best.pt"))):
            arch = os.path.basename(ck)[:-11]
            jobs.append((ck, arch, "nominal", "cv_f0", arch + "_f0", "oasis1ours_f0test", f1o, l1o))
    for ck, arch, kind, grp, tag, setname, files, lab in jobs:
        fn = os.path.join(OUT, f"{grp}__{tag}__{setname}.npz")
        if os.path.exists(fn) and os.path.getmtime(fn) > os.path.getmtime(ck):
            continue
        m, is_moe = load_model(ck, arch, kind)
        np.savez_compressed(fn, **predict(m, is_moe, kind, files, lab))
        print("wrote", os.path.basename(fn), flush=True)
        del m; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
