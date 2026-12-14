# -*- coding: utf-8 -*-
"""Full-volume companion of prep_oasis_official.py (revision 1, IEEE Access).

Streams the twelve official OASIS-1 archives again and keeps, for every first session (MR1), the complete
atlas-registered volumes (T88_111, 176 x 208 x 176, 1 mm):
  * *_t88_masked_gfc.img   skull-stripped, bias-corrected  -> 'masked'
  * *_t88_gfc.img          same image before brain masking  -> 'unmasked'
They are needed for (i) the volumetric (3-D) subject-level model, (ii) the registration template used to bring the
external OASIS-2 cohort into the same atlas space, and (iii) the image-based check that no OASIS-2 participant is
also an OASIS-1 participant.
For the 198 participants of the primary cohort the raw MPRAGE acquisitions of MR1 are also kept, so that the
OASIS-2 preprocessing (src/prep_oasis2_t88.py) can be applied to OASIS-1 itself; this separates the effect of
re-implemented preprocessing from the effect of a new cohort in the external validation. Nothing else is written.

Output: data/oasis1_vol/OAS1_xxxx.npz (int16 arrays 'masked', 'unmasked'; x,y,z order as in prep_oasis_official.py)
        data/oasis1_raw/OAS1_xxxx_MR1/mpr-k.{hdr,img}   (primary cohort only)
        data/oasis1_vol/done_disc<k>.txt.  Re-running skips finished discs."""
import os, re, sys, tarfile, time, urllib.request
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "oasis1_vol")
RAW_OUT = os.path.join(HERE, "data", "oasis1_raw")
URL = "https://download.nrg.wustl.edu/data/oasis_cross-sectional_disc{}.tar.gz"
SHAPE = (176, 208, 176)
KEEP = {"masked": re.compile(r"(OAS1_\d{4})_MR1/PROCESSED/MPRAGE/T88_111/.*_t88_masked_gfc\.img$"),
        "unmasked": re.compile(r"(OAS1_\d{4})_MR1/PROCESSED/MPRAGE/T88_111/.*_t88_gfc\.img$")}
RAW_RX = re.compile(r"(OAS1_\d{4})_MR1/RAW/OAS1_\d{4}_MR1_(mpr-\d+)_anon\.(hdr|img)$")


def primary_cohort():
    d = pd.read_excel(os.path.join(HERE, "data", "meta", "oasis_cross-sectional.xlsx"))
    d = d[d["ID"].str.endswith("_MR1") & (d["Age"] >= 60) & d["CDR"].notna()]
    return set(d["ID"].str[:9])


PRIMARY = primary_cohort()


def vol(buf):
    return np.frombuffer(buf, dtype=">i2").reshape(SHAPE, order="F").astype(np.int16)


def do_disc(k):
    flag = os.path.join(OUT, f"done_disc{k}.txt")
    if os.path.exists(flag):
        print(f"[skip] disc{k}", flush=True); return
    t0 = time.time(); pend = {}; n = 0
    with urllib.request.urlopen(URL.format(k), timeout=120) as r, tarfile.open(fileobj=r, mode="r|gz") as tf:
        for mem in tf:
            if not mem.isfile():
                continue
            rm = RAW_RX.search(mem.name)
            if rm and rm.group(1) in PRIMARY:
                d = os.path.join(RAW_OUT, f"{rm.group(1)}_MR1"); os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f"{rm.group(2)}.{rm.group(3)}"), "wb") as f:
                    f.write(tf.extractfile(mem).read())
                continue
            for kind, rx in KEEP.items():
                m = rx.search(mem.name)
                if m:
                    subj = m.group(1)
                    pend.setdefault(subj, {})[kind] = tf.extractfile(mem).read()
                    if len(pend[subj]) == len(KEEP):
                        got = pend.pop(subj)
                        np.savez_compressed(os.path.join(OUT, f"{subj}.npz"),
                                            masked=vol(got["masked"]), unmasked=vol(got["unmasked"]))
                        n += 1
                    break
    if pend:
        print(f"[disc{k}] incomplete subjects: {sorted(pend)}", flush=True)
    open(flag, "w").write(f"{n}\n")
    print(f"[disc{k}] {n} subjects in {round(time.time() - t0)} s", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for k in [int(a) for a in sys.argv[1:]] or list(range(1, 13)):
        for attempt in range(3):
            try:
                do_disc(k); break
            except Exception as e:                       # network hiccup: retry the disc
                print(f"[disc{k}] attempt {attempt + 1} failed: {e}", flush=True); time.sleep(30)
