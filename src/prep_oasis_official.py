# -*- coding: utf-8 -*-
"""Build the official-release OASIS-1 slice set used for the primary analysis.

Streams the twelve official OASIS-1 cross-sectional archives (oasis_cross-sectional_disc{1..12}.tar.gz,
https://download.nrg.wustl.edu/data/) and keeps, for every first session (MR1), only
  * PROCESSED/MPRAGE/T88_111/*_t88_masked_gfc.img   skull-stripped, bias-corrected, atlas-registered (T88, 1 mm)
  * PROCESSED/MPRAGE/T88_111/*_t88_gfc.img          the same image before brain masking (preprocessing ablation)
  * FSL_SEG/*_fseg.img                              FAST tissue labels (1 CSF, 2 GM, 3 WM) for CAM regions
Nothing else is written to disk. From each volume the axial band z = Z0..Z1 (step ZS) of the atlas grid is
saved as 8-bit PNG; this band runs from the medial temporal lobe / hippocampal level to the body of the lateral
ventricles. Intensities are scaled per subject by the 99.5th percentile of brain voxels, and the same scale is
applied to the unmasked image.

Output: data/oasis_t88/{masked,unmasked,fseg}/OAS1_xxxx_z<z>.png  and  data/oasis_t88/done_disc<k>.txt
Re-running skips finished discs."""
import os, io, re, sys, tarfile, time, urllib.request
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "oasis_t88")
URL = "https://download.nrg.wustl.edu/data/oasis_cross-sectional_disc{}.tar.gz"
SHAPE = (176, 208, 176)
Z0, Z1, ZS = 48, 100, 2
KEEP = {"masked": re.compile(r"(OAS1_\d{4})_MR1/PROCESSED/MPRAGE/T88_111/.*_t88_masked_gfc\.img$"),
        "unmasked": re.compile(r"(OAS1_\d{4})_MR1/PROCESSED/MPRAGE/T88_111/.*_t88_gfc\.img$"),
        "fseg": re.compile(r"(OAS1_\d{4})_MR1/FSL_SEG/.*_fseg\.img$")}


def vol(buf, dtype):
    """Analyze 7.5 .img payload -> x,y,z array (x fastest, big-endian)."""
    return np.frombuffer(buf, dtype=dtype).reshape(SHAPE, order="F")


def to_slice(a):
    return np.rot90(a)                                  # anterior up, as in the T88 previews


def write_subject(subj, got):
    m = vol(got["masked"], ">i2").astype(np.float32)
    u = vol(got["unmasked"], ">i2").astype(np.float32)
    s = vol(got["fseg"], np.uint8)
    scale = np.percentile(m[m > 0], 99.5)
    for z in range(Z0, Z1 + 1, ZS):
        for kind, a in (("masked", m), ("unmasked", u)):
            im = (255 * to_slice(a[:, :, z]) / scale).clip(0, 255).astype(np.uint8)
            Image.fromarray(im).save(os.path.join(OUT, kind, f"{subj}_z{z:03d}.png"))
        Image.fromarray(to_slice(s[:, :, z]).astype(np.uint8)).save(os.path.join(OUT, "fseg", f"{subj}_z{z:03d}.png"))


def do_disc(k):
    flag = os.path.join(OUT, f"done_disc{k}.txt")
    if os.path.exists(flag):
        print(f"[skip] disc{k}", flush=True); return
    t0 = time.time(); pend = {}; n = 0
    with urllib.request.urlopen(URL.format(k), timeout=120) as r, tarfile.open(fileobj=r, mode="r|gz") as tf:
        for mem in tf:
            if not mem.isfile():
                continue
            for kind, rx in KEEP.items():
                hit = rx.search(mem.name)
                if hit:
                    subj = hit.group(1)
                    pend.setdefault(subj, {})[kind] = tf.extractfile(mem).read()
                    if len(pend[subj]) == 3:
                        write_subject(subj, pend.pop(subj)); n += 1
                    break
    if pend:
        print(f"[disc{k}] incomplete subjects: {sorted(pend)}", flush=True)
    open(flag, "w").write(f"{n} subjects, {round(time.time() - t0)} s\n")
    print(f"[disc{k}] {n} subjects in {round(time.time() - t0)} s", flush=True)


if __name__ == "__main__":
    for d in ("masked", "unmasked", "fseg"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    discs = [int(a) for a in sys.argv[1:]] or list(range(1, 13))
    for k in discs:
        for attempt in range(3):
            try:
                do_disc(k); break
            except Exception as e:                       # network hiccup: retry the whole disc
                print(f"[disc{k}] attempt {attempt + 1} failed: {e!r}", flush=True); time.sleep(10)
    print("PREP_DONE", flush=True)
