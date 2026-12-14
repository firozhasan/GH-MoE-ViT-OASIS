# -*- coding: utf-8 -*-
"""Re-implementation of the OASIS T88 preprocessing (ANTsPy), applied identically to OASIS-2 (external cohort) and to
the raw OASIS-1 scans of the primary cohort (to separate the pipeline shift from the cohort shift).
The official OASIS-1 images were produced with the WashU 4dfp tools: motion-corrected average of the 3-4 MPRAGE
acquisitions, gain-field correction, 12-parameter affine registration to the Talairach-Tournoux (T88) atlas space
(1 mm, 176 x 208 x 176) and atlas-based brain masking. This script approximates those steps:
  1 raw voxel order (sagittal, 256 x 256 x 128, 1 x 1 x 1.25 mm) -> T88 axis order (L-R, P-A, I-S); the left-right
    sense was fixed on OASIS-1 subjects by registering raw scans to their own official T88 image (r = 0.97-0.99
    without a flip, 0.57-0.64 with one)
  2 rigid registration of every acquisition to the first and averaging
  3 N4 bias-field correction
  4 affine (12-parameter) registration to an OASIS-1 T88 template (mean of the official unmasked T88 images,
    each scaled by its 99.5th brain percentile), global-correlation metric on all voxels inside the template brain
    mask dilated by 8 mm (deterministic, brain-focused), linear interpolation, 1 mm T88 grid
  5 brain mask: the official OASIS-1 masked images all use one fixed atlas brain mask in T88 space (identical
    1667.3 mL support in every subject; recovered here as the voxels inside >= 50 % of the official masks), so the
    same fixed mask is applied to the affine-registered image
  6 the same slice extraction as the primary analysis: z = 48-100 (step 2), scaled by the 99.5th percentile of brain
    voxels, 8-bit, rotated as in prep_oasis_official.py
Output: data/<name>/vol/<subj>.npz (masked, unmasked as int16 scaled to brain p99.5 = 1000; mask uint8; qc),
        data/<name>/masked/<subj>_z<z>.png, data/<name>/qc/<subj>.png, data/templates/t88_{mean,mask}.nii.gz
Usage: python src/prep_t88_ours.py template
       python src/prep_t88_ours.py run oasis2|oasis1raw [--workers 6 --threads 4]"""
import os, sys, glob, json, re, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TPL = os.path.join(HERE, "data", "templates")
Z0, Z1, ZS = 48, 100, 2
SRC = {"oasis2": (os.path.join(HERE, "data", "oasis2", "raw"), "OAS2_????_MR1", "mpr-*.nifti.hdr",
                  os.path.join(HERE, "data", "oasis2_t88")),
       "oasis1raw": (os.path.join(HERE, "data", "oasis1_raw"), "OAS1_????_MR1", "mpr-*.hdr",
                     os.path.join(HERE, "data", "oasis1_ours"))}


def build_template():
    import ants
    fs = sorted(glob.glob(os.path.join(HERE, "data", "oasis1_vol", "OAS1_*.npz")))
    acc = None; macc = None
    for f in fs:
        z = np.load(f); u = z["unmasked"].astype(np.float32); m = z["masked"] > 0
        u /= np.percentile(u[m], 99.5)
        acc = u if acc is None else acc + u; macc = m.astype(np.float32) if macc is None else macc + m
    mean = acc / len(fs); mprob = macc / len(fs)
    os.makedirs(TPL, exist_ok=True)
    ants.image_write(ants.from_numpy(mean.astype(np.float32)), os.path.join(TPL, "t88_mean.nii.gz"))
    ants.image_write(ants.from_numpy((mprob >= 0.5).astype(np.float32)), os.path.join(TPL, "t88_mask.nii.gz"))
    ants.image_write(ants.from_numpy(mprob.astype(np.float32)), os.path.join(TPL, "t88_maskprob.nii.gz"))
    json.dump({"n_subjects": len(fs), "subjects": [os.path.basename(f)[:9] for f in fs]},
              open(os.path.join(TPL, "template_info.json"), "w"), indent=1)
    print("template from", len(fs), "OASIS-1 subjects")


def native(p):
    import ants, nibabel as nib
    a = np.asarray(nib.load(p).dataobj).squeeze().astype(np.float32).transpose(2, 0, 1)
    return ants.from_numpy(np.ascontiguousarray(a), spacing=(1.25, 1.0, 1.0))


def to_slice(a):
    return np.rot90(a)


def _det(ants, ra):
    """determinant of the linear part of the forward affine (~ inverse of the OASIS atlas scaling factor)"""
    try:
        tx = ants.read_transform(ra["fwdtransforms"][-1]); return float(np.linalg.det(np.array(tx.parameters[:9]).reshape(3, 3)))
    except Exception:
        return None


def _corr(ra, tpl, tmask):
    u = ra["warpedmovout"].numpy(); t = tpl.numpy(); tm = tmask.numpy() > 0.5
    return float(np.corrcoef(u[tm], t[tm])[0, 1])


def acceptable(c, d):
    return c >= 0.40 and (d is None or 0.45 <= d <= 1.6)


def register(ants, tpl, tmask, n4):
    """affine registration to the T88 template. The primary setting (global correlation inside the dilated template
    brain mask, dense sampling) fails for some heads (wrong scale or orientation; template correlation < 0). If the
    result fails the QC rule (template-brain correlation >= 0.40 and affine determinant in [0.45, 1.6]), two fallbacks
    are tried and the attempt with the highest template-brain correlation is kept: (a) the same affine registration
    started from a multi-start rigid search (ants.affine_initializer), (b) a staged translation-rigid-similarity-affine
    registration (TRSAA, mutual information). Every attempt is recorded in the QC."""
    dil = ants.iMath(tmask, "MD", 8)                                         # brain-focused metric, as atlas registration
    att = []
    ra = ants.registration(tpl, n4, type_of_transform="Affine", mask=dil, aff_metric="GC", aff_random_sampling_rate=1.0)
    att.append(("affine_gc", ra, _corr(ra, tpl, tmask), _det(ants, ra)))
    if not acceptable(att[-1][2], att[-1][3]):
        try:
            init = ants.affine_initializer(tpl, n4, search_factor=15, radian_fraction=0.15, use_principal_axis=False,
                                           local_search_iterations=10, mask=dil)
            rb = ants.registration(tpl, n4, type_of_transform="Affine", initial_transform=init, mask=dil, aff_metric="GC",
                                   aff_random_sampling_rate=1.0)
            att.append(("affine_gc_multistart", rb, _corr(rb, tpl, tmask), _det(ants, rb)))
        except Exception as e:
            att.append(("affine_gc_multistart", None, -2.0, None))
    if not any(acceptable(a[2], a[3]) for a in att):
        rc = ants.registration(tpl, n4, type_of_transform="TRSAA", mask=dil)
        att.append(("trsaa_mi", rc, _corr(rc, tpl, tmask), _det(ants, rc)))
    ok = [a for a in att if a[1] is not None and acceptable(a[2], a[3])]
    best = max(ok or [a for a in att if a[1] is not None], key=lambda a: a[2])
    return best[1], {"method": best[0], "corr": best[2], "det": best[3],
                     "attempts": {a[0]: [round(a[2], 4), None if a[3] is None else round(a[3], 4)] for a in att}}


def process(subj_dir, out, tpl, tmask, threads):
    import ants
    from PIL import Image
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(threads)
    subj = os.path.basename(subj_dir)[:9]
    fn = os.path.join(out, "vol", f"{subj}.npz")
    if os.path.exists(fn):
        return subj, "skip"
    t0 = time.time()
    scans = sorted(glob.glob(os.path.join(subj_dir, SRC_PATTERN)), key=lambda p: int(re.search(r"mpr-(\d+)", p).group(1)))
    imgs = [native(p) for p in scans]
    ref = imgs[0]; acc = ref.numpy().copy()
    for im in imgs[1:]:
        r = ants.registration(ref, im, type_of_transform="Rigid")
        acc += r["warpedmovout"].numpy()
    avg = ants.from_numpy(acc / len(imgs), spacing=ref.spacing)
    head = ants.get_mask(avg, low_thresh=float(np.percentile(avg.numpy(), 60)), cleanup=2)
    n4 = ants.n4_bias_field_correction(avg, mask=head, shrink_factor=4)
    ra, reg = register(ants, tpl, tmask, n4)
    un = ra["warpedmovout"]                                                  # T88 grid, 176 x 208 x 176
    m = tmask.numpy() > 0.5                                                  # the fixed atlas mask, as in the release
    u = un.numpy(); scale = np.percentile(u[m], 99.5)
    mk = u * m
    qc = {"n_acquisitions": len(imgs), "corr_template_brain": reg["corr"],
          "head_outside_mask_frac": float((u[~m] > 0.2 * scale).mean()), "seconds": round(time.time() - t0, 1),
          "registration": reg["method"], "attempts": reg["attempts"]}
    if reg.get("det") is not None:
        qc["affine_det"] = reg["det"]
    np.savez_compressed(fn, masked=np.round(1000 * mk / scale).clip(-32768, 32767).astype(np.int16),
                        unmasked=np.round(1000 * u / scale).clip(-32768, 32767).astype(np.int16),
                        mask=m.astype(np.uint8), qc=json.dumps(qc))
    for z in range(Z0, Z1 + 1, ZS):
        im = (255 * to_slice(mk[:, :, z]) / scale).clip(0, 255).astype(np.uint8)
        Image.fromarray(im).save(os.path.join(out, "masked", f"{subj}_z{z:03d}.png"))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.2))
    for i, (sl, tt) in enumerate(((to_slice(mk[:, :, 60]), "z60"), (to_slice(mk[:, :, 84]), "z84"),
                                  (to_slice(mk[88]), "sag"), (to_slice(u[:, 104]), "cor unmasked"))):
        ax[i].imshow(sl, cmap="gray", vmin=0, vmax=scale); ax[i].set_title(tt); ax[i].axis("off")
    fig.suptitle(f"{subj}  r={qc['corr_template_brain']:.3f}")
    plt.savefig(os.path.join(out, "qc", f"{subj}.png"), dpi=50); plt.close(fig)
    return subj, qc


SRC_PATTERN = None


def _init(pattern, threads):
    global SRC_PATTERN
    SRC_PATTERN = pattern
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)


def _work(args):
    import ants
    subj_dir, out, threads = args
    tpl = ants.image_read(os.path.join(TPL, "t88_mean.nii.gz")); tmask = ants.image_read(os.path.join(TPL, "t88_mask.nii.gz"))
    try:
        return process(subj_dir, out, tpl, tmask, threads)
    except Exception as e:
        return os.path.basename(subj_dir), f"ERROR {e!r}"


def run(name, workers, threads, only=None, redo=False):
    from multiprocessing import get_context
    src, sglob, pattern, out = SRC[name]
    for d in ("vol", "masked", "qc"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    dirs = sorted(glob.glob(os.path.join(src, sglob)))
    if only:
        dirs = [d for d in dirs if os.path.basename(d)[:9] in only]
    # a subject directory is complete when the download script has written all its acquisitions
    # skip directories still being written by a running download (modified in the last 10 minutes)
    fresh = lambda d: time.time() - max(os.path.getmtime(p) for p in glob.glob(os.path.join(d, "*")) + [d]) < 600
    if redo:                                                                # re-run subjects whose stored QC fails
        for d in dirs:
            fn = os.path.join(out, "vol", os.path.basename(d)[:9] + ".npz")
            if os.path.exists(fn):
                q = json.loads(str(np.load(fn)["qc"]))
                if not acceptable(q["corr_template_brain"], q.get("affine_det")):
                    os.remove(fn); print("redo", os.path.basename(d)[:9], q["corr_template_brain"], q.get("affine_det"), flush=True)
    jobs = [(d, out, threads) for d in dirs if glob.glob(os.path.join(d, pattern)) and not fresh(d)
            and not os.path.exists(os.path.join(out, "vol", os.path.basename(d)[:9] + ".npz"))]
    print(f"{name}: {len(jobs)} subjects", flush=True)
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(pattern, threads)) as pool:
        for subj, qc in pool.imap_unordered(_work, jobs):
            print(subj, qc if isinstance(qc, str) else json.dumps(qc), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("name", nargs="?")
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", nargs="*"); ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    if a.cmd == "template":
        build_template()
    else:
        run(a.name, a.workers, a.threads, a.only, a.redo)
