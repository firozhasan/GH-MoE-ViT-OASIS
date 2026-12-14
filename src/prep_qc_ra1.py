# -*- coding: utf-8 -*-
"""Preprocessing quality control for the revision (Reviewer 2.7; Supplement S12) -> results_ra1/prep_qc.json
  official_mask  the released OASIS-1 masked atlas-space images: non-zero support of every image compared with the
                 most common support (one fixed atlas brain mask?)
  oasis1_ours    raw OASIS-1 scans re-processed with src/prep_t88_ours.py: Pearson r with the released masked image of
                 the same participant inside the fixed mask
  per dataset    registration QC of the re-implemented pipeline (template correlation, affine determinant, fallbacks)
Usage: python src/prep_qc_ra1.py"""
import os, glob, json, hashlib
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    out = {}
    fs = sorted(glob.glob(os.path.join(HERE, "data", "oasis1_vol", "OAS1_*.npz")))
    H, vol = {}, {}
    for f in fs:
        m = np.load(f)["masked"] != 0
        h = hashlib.sha1(np.packbits(m).tobytes()).hexdigest(); H[os.path.basename(f)[:9]] = h; vol[h] = int(m.sum())
    hs, cnt = np.unique(list(H.values()), return_counts=True); mode = hs[cnt.argmax()]
    out["official_mask"] = {"n_checked": len(H), "n_identical": int(cnt.max()), "volume_ml": vol[mode] / 1000.0,
                            "n_distinct_supports": int(len(hs)),
                            "differing": sorted(s for s, h in H.items() if h != mode)}
    for ds, name in (("oasis1_ours", "oasis1_ours"), ("oasis2_t88", "oasis2")):
        Q, R = {}, {}
        for f in sorted(glob.glob(os.path.join(HERE, "data", ds, "vol", "*.npz"))):
            z = np.load(f); s = os.path.basename(f)[:9]; Q[s] = json.loads(str(z["qc"]))
            if ds == "oasis1_ours":
                fo = os.path.join(HERE, "data", "oasis1_vol", f"{s}.npz")
                if os.path.exists(fo):
                    a = z["masked"].astype(np.float32); b = np.load(fo)["masked"].astype(np.float32); m = z["mask"] > 0
                    R[s] = float(np.corrcoef(a[m], b[m])[0, 1])
        c = np.array([q["corr_template_brain"] for q in Q.values()])
        d = np.array([q.get("affine_det", np.nan) for q in Q.values()])
        fb = [s for s, q in Q.items() if q.get("registration", "affine_gc") != "affine_gc"]
        bad = [s for s, q in Q.items() if not (q["corr_template_brain"] >= 0.40 and 0.45 <= q.get("affine_det", 1) <= 1.6)]
        out[name] = {"n": len(Q), "template_r_median": float(np.median(c)), "template_r_min": float(c.min()),
                     "affine_det_range": [float(np.nanmin(d)), float(np.nanmax(d))], "fallback_used": fb,
                     "failing_qc": bad, "n_acquisitions": {str(k): int(v) for k, v in zip(*np.unique([q["n_acquisitions"] for q in Q.values()], return_counts=True))}}
        if R:
            r = np.array(list(R.values()))
            out[name].update({"r_official_median": float(np.median(r)), "r_official_min": float(r.min()),
                              "r_official": R})
    out["n_total"] = out["oasis1_ours"]["n"] + out["oasis2"]["n"]
    out["fallback_used"] = len(out["oasis1_ours"]["fallback_used"]) + len(out["oasis2"]["fallback_used"])
    json.dump(out, open(os.path.join(HERE, "results_ra1", "prep_qc.json"), "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "r_official"})
                      for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
