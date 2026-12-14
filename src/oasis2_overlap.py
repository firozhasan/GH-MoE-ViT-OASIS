# -*- coding: utf-8 -*-
"""Participant overlap between OASIS-2 (external cohort) and OASIS-1 (training cohort), by image similarity.
OASIS-1 and OASIS-2 were both recruited through the Washington University Knight ADRC and do not publish a cross-map
of participants, so a person scanned in both could otherwise appear in training and external test sets.
Every OASIS-2 first-visit image processed by src/prep_t88_ours.py is compared with every OASIS-1 first-session image
in T88 space (2 mm, inside the fixed atlas brain mask, Pearson r of intensities):
  * against the official OASIS-1 images (all MR1 sessions of the release) and
  * against the OASIS-1 raw scans re-processed with the same pipeline (primary cohort), which removes pipeline effects.
Reference distributions: same scan, two pipelines (OASIS-1 official vs re-processed, same subject) and different
people: re-processed vs official OASIS-1 (null for the comparison with official images) and same-pipeline pairs of
different people (OASIS-2 vs OASIS-2 and re-processed OASIS-1 vs re-processed OASIS-1; null for the comparison with
re-processed images). A pair is flagged when its r exceeds the largest different-person r of the matching null.
Flagged pairs are then checked for sex agreement; flagged OASIS-2 participants are excluded from the external set.
The robust z of the best match against that image's other correlations is reported as a descriptive measure.
Output: results_ra1/oasis2_overlap.json"""
import os, sys, glob, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(__file__))


def ds2(v):
    return v.astype(np.float32).reshape(88, 2, 104, 2, 88, 2).mean((1, 3, 5))


def zrows(X):
    X = X - X.mean(1, keepdims=True); return X / np.linalg.norm(X, axis=1, keepdims=True)


def main():
    import nibabel as nib
    m = ds2((nib.load(os.path.join(HERE, "data", "templates", "t88_mask.nii.gz")).get_fdata() > 0.5).astype(np.float32)) > 0.99
    def vec(a):
        return ds2(a)[m]
    o1 = sorted(glob.glob(os.path.join(HERE, "data", "oasis1_vol", "OAS1_*.npz")))
    S1 = [os.path.basename(f)[:9] for f in o1]; X1 = zrows(np.stack([vec(np.load(f)["masked"]) for f in o1]))
    o1o = sorted(glob.glob(os.path.join(HERE, "data", "oasis1_ours", "vol", "OAS1_*.npz")))
    S1o = [os.path.basename(f)[:9] for f in o1o]; X1o = zrows(np.stack([vec(np.load(f)["masked"]) for f in o1o]))
    o2 = sorted(glob.glob(os.path.join(HERE, "data", "oasis2_t88", "vol", "OAS2_*.npz")))
    S2 = [os.path.basename(f)[:9] for f in o2]; X2 = zrows(np.stack([vec(np.load(f)["masked"]) for f in o2]))
    # reference: OASIS-1 re-processed vs official
    R11 = X1o @ X1.T; idx = {s: i for i, s in enumerate(S1)}
    same = np.array([R11[i, idx[s]] for i, s in enumerate(S1o)])
    diff = np.array([R11[i, j] for i, s in enumerate(S1o) for j, t in enumerate(S1) if t != s])
    R21 = X2 @ X1.T; R21o = X2 @ X1o.T
    thr = float(diff.max())
    d1 = pd.read_excel(os.path.join(HERE, "data", "meta", "oasis_cross-sectional.xlsx")); d1 = d1[d1["ID"].str.endswith("_MR1")]
    d1 = d1.assign(subj=d1["ID"].str[:9]).set_index("subj")
    d2 = pd.read_excel(os.path.join(HERE, "data", "meta", "oasis_longitudinal_demographics.xlsx"))
    d2 = d2[d2["Visit"] == 1].set_index("Subject ID")
    # same-pipeline different-person null
    R22 = X2 @ X2.T; R11o = X1o @ X1o.T
    iu2 = np.triu_indices(len(S2), 1); iu1 = np.triu_indices(len(S1o), 1)
    same_pipe = np.concatenate([R22[iu2], R11o[iu1]])
    thr_o = float(same_pipe.max())
    def info(s, t, r, z, via):
        return {"oasis2": s, "oasis1": t, "r": float(r), "robust_z": float(z), "via": via,
                "sex_oasis2": d2.loc[s, "M/F"], "sex_oasis1": d1.loc[t, "M/F"],
                "age_oasis2_visit1": int(d2.loc[s, "Age"]), "age_oasis1": int(d1.loc[t, "Age"]),
                "cdr_oasis2_visit1": float(d2.loc[s, "CDR"]), "cdr_oasis1": None if pd.isna(d1.loc[t, "CDR"]) else float(d1.loc[t, "CDR"])}
    flagged, best = [], []
    for i, s in enumerate(S2):
        r = R21[i]; j = int(r.argmax()); med = np.median(r); mad = 1.4826 * np.median(np.abs(r - med))
        z = (r[j] - med) / mad
        ro = R21o[i]; jo = int(ro.argmax()); medo = np.median(ro); mado = 1.4826 * np.median(np.abs(ro - medo))
        zo = (ro[jo] - medo) / mado
        best.append({"oasis2": s, "best_oasis1": S1[j], "r": float(r[j]), "robust_z": float(z),
                     "best_oasis1_reprocessed": S1o[jo], "r_reprocessed": float(ro[jo]), "robust_z_reprocessed": float(zo)})
        hit_off, hit_rep = r[j] > thr, ro[jo] > thr_o
        if hit_off or hit_rep:
            if hit_off:
                f = info(s, S1[j], r[j], z, "official" + ("+reprocessed" if hit_rep else ""))
                if hit_rep:
                    f["oasis1_reprocessed_match"] = S1o[jo]; f["r_reprocessed"] = float(ro[jo])
            else:
                f = info(s, S1o[jo], ro[jo], zo, "reprocessed")
            flagged.append(f)
    out = {"n_oasis1_official": len(S1), "n_oasis1_reprocessed": len(S1o), "n_oasis2": len(S2),
           "same_subject_two_pipelines_r": {"min": float(same.min()), "median": float(np.median(same)), "max": float(same.max())},
           "different_subject_r": {"median": float(np.median(diff)), "p99.9": float(np.percentile(diff, 99.9)), "max": thr},
           "different_person_same_pipeline_r": {"n_pairs": int(same_pipe.size), "median": float(np.median(same_pipe)), "p99.9": float(np.percentile(same_pipe, 99.9)), "max": thr_o},
           "threshold_official": thr, "threshold_reprocessed": thr_o,
           "same_subject_below_threshold": [{"oasis1": S1o[i], "r": float(same[i])} for i in np.where(same <= thr)[0]],
           "oasis2_best_match_r": {"median": float(np.median([b["r"] for b in best])), "max": float(max(b["r"] for b in best))},
           "flagged": flagged, "exclude": sorted({f["oasis2"] for f in flagged if f["sex_oasis2"] == f["sex_oasis1"]}),
           "flagged_sex_mismatch": [f for f in flagged if f["sex_oasis2"] != f["sex_oasis1"]], "best_matches": best}
    # summary of the excluded pairs and of the remaining external set
    from data_cv import cohort_subjects, cdr_label
    prim = set(cohort_subjects("t88m", "age60")[0])
    ex = [f for f in flagged if f["oasis2"] in set(out["exclude"])]
    agediff = [f["age_oasis1"] - f["age_oasis2_visit1"] for f in ex]
    v1cdr = d2["CDR"]
    keep = [s for s in S2 if s not in set(out["exclude"]) and not pd.isna(v1cdr.get(s))]
    lab = [cdr_label(v1cdr[s]) for s in keep]
    out["summary"] = {
        "n_excluded": len(ex), "n_excluded_matched_to_primary_cohort": sum(f["oasis1"] in prim for f in ex),
        "n_primary_cohort": len(prim),
        "age_difference_oasis1_minus_oasis2_visit1": {str(k): agediff.count(k) for k in sorted(set(agediff))},
        "n_same_cdr": sum(f["cdr_oasis2_visit1"] == f["cdr_oasis1"] for f in ex),
        "n_with_reprocessed_r_ge_0.985": sum(f.get("r_reprocessed", 0) >= 0.985 for f in ex),
        "n_with_reprocessed_comparison": sum("r_reprocessed" in f for f in ex),
        "excluded_min_r_reprocessed": float(min(f["r_reprocessed"] for f in ex if "r_reprocessed" in f)),
        "remaining_max_r_reprocessed": float(max(b["r_reprocessed"] for b in best if b["oasis2"] not in set(out["exclude"]))),
        "n_remaining": len(keep), "remaining_by_class": {str(c): lab.count(c) for c in sorted(set(lab))},
        "remaining_sex": {k: int(v) for k, v in d2.loc[keep, "M/F"].value_counts().items()},
        "remaining_age": {"mean": float(d2.loc[keep, "Age"].mean()), "sd": float(d2.loc[keep, "Age"].std()),
                          "min": int(d2.loc[keep, "Age"].min()), "max": int(d2.loc[keep, "Age"].max())}}
    json.dump(out, open(os.path.join(HERE, "results_ra1", "oasis2_overlap.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("best_matches",)}, indent=1))


if __name__ == "__main__":
    main()
