# -*- coding: utf-8 -*-
"""Assemble the public repository (code, configurations, manifests, result files) in ../GH-MoE-ViT-repo.
Excluded: OASIS images and any file derived from them pixel by pixel (PNG slices, volumes, attribution figures),
model checkpoints, OASIS spreadsheets, labels and demographics of OASIS participants (removed from manifests and
prediction files; scripts/attach_labels.py restores the labels from the user's own OASIS download), the manuscripts,
and the PlantVillage project files. Re-runnable: the target folder is rebuilt from scratch (its .git is kept)."""
import os, shutil, glob, csv, json, re
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(os.path.dirname(HERE), "GH-MoE-ViT-repo")
PV = re.compile(r"(^|_)pv(_|\.|\d)|plantvillage|pv_groups", re.I)
KEEP_LABELS = ("results_cv/kag_", "results_leak/", "results_subject/", "results_r5/leak3/")   # community slice set


def copy(src, rel=None):
    rel = rel or os.path.relpath(src, HERE); out = os.path.join(DST, rel)
    os.makedirs(os.path.dirname(out), exist_ok=True); shutil.copy2(src, out)


PERSON_KEYS = re.compile(r"^(sex|age|cdr)_oasis")


def scrub(o):
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items() if not PERSON_KEYS.match(k)}
    if isinstance(o, list):
        return [scrub(v) for v in o]
    return o


def main():
    if os.path.exists(DST):
        for x in os.listdir(DST):
            if x != ".git":
                p = os.path.join(DST, x); shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    os.makedirs(DST, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(HERE, "src", "*.py"))):
        if not PV.search(os.path.basename(f)):
            copy(f)
    for f in ("run_cv.py", "run_r5.py", "run_oasis_subject.py", "finish_r5.sh"):
        copy(os.path.join(HERE, f))
    for f in glob.glob(os.path.join(HERE, "slurm", "*")) + glob.glob(os.path.join(HERE, "tests", "*.py")) + \
            glob.glob(os.path.join(HERE, "scripts", "*.py")):
        copy(f)
    # manifests without OASIS labels or demographics
    os.makedirs(os.path.join(DST, "repro"), exist_ok=True)
    for name, cols in (("fold_manifest.csv", ["repeat", "fold", "subject", "partition"]),
                       ("nested_manifest.csv", None), ("slice_manifest.csv", ["file", "subject", "z"])):
        rows = list(csv.DictReader(open(os.path.join(HERE, "repro", name))))
        cols = cols or list(rows[0])
        with open(os.path.join(DST, "repro", name), "w", newline="") as fo:
            w = csv.DictWriter(fo, cols); w.writeheader(); [w.writerow({c: r[c] for c in cols}) for r in rows]
    for f in ("config.json", "requirements-lock.txt", "COMMANDS.md"):
        copy(os.path.join(HERE, "repro", f))
    # results: JSON, logs and predictions; no checkpoints or images
    n_strip = 0
    for f in sorted(glob.glob(os.path.join(HERE, "results_*", "**", "*"), recursive=True)):
        rel = os.path.relpath(f, HERE).replace(os.sep, "/")
        if os.path.isdir(f) or not f.endswith((".json", ".npz", ".txt", ".md", ".log")):
            continue
        if rel.startswith("results/") or PV.search(rel):
            continue
        if rel.endswith(".npz") and not rel.startswith(KEEP_LABELS):
            z = dict(np.load(f, allow_pickle=False))
            for k in ("y", "yv"):
                z.pop(k, None)
            z["labels_removed"] = np.array(1)
            out = os.path.join(DST, rel); os.makedirs(os.path.dirname(out), exist_ok=True)
            np.savez_compressed(out, **z); n_strip += 1
        elif rel.endswith(".json"):
            # per-participant OASIS demographics and CDR (sex_*, age_*, cdr_* of the overlap check, also copied into
            # external.json) are removed; aggregate counts stay
            o = json.load(open(f)); n0 = json.dumps(o)
            o = scrub(o)
            out = os.path.join(DST, rel); os.makedirs(os.path.dirname(out), exist_ok=True)
            if json.dumps(o) == n0:
                copy(f)
            else:
                json.dump(o, open(out, "w"), indent=1)
        else:
            copy(f)
    shutil.copy2(os.path.join(HERE, "REPO_README.md"), os.path.join(DST, "README.md"))
    shutil.copy2(os.path.join(HERE, "LICENSE"), os.path.join(DST, "LICENSE"))
    with open(os.path.join(DST, ".gitignore"), "w") as fo:
        fo.write("data/\ncheckpoints/\n*.pt\n__pycache__/\n*.png\n*.docx\n*.pdf\n")
    print("repository assembled in", DST, "| prediction files with labels removed:", n_strip)


if __name__ == "__main__":
    main()
