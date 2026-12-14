# -*- coding: utf-8 -*-
"""External cohort (revision 1, IEEE Access): OASIS-2 raw MPRAGE scans of the first visit.

OASIS-2 (Marcus et al., J. Cogn. Neurosci. 2010) is distributed only as raw scans
(https://download.nrg.wustl.edu/data/OAS2_RAW_PART{1,2}.tar.gz). For every participant we keep the 3-4 individual
MPRAGE acquisitions of the first visit (MR1); later visits are not used. Processing to the OASIS-1 atlas space is
done separately by src/prep_oasis2_t88.py.

Output: data/oasis2/raw/OAS2_xxxx_MR1/mpr-k.nifti.{hdr,img}; data/oasis2/raw/done_part<k>.txt"""
import os, re, sys, tarfile, time, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "oasis2", "raw")
URL = "https://download.nrg.wustl.edu/data/OAS2_RAW_PART{}.tar.gz"
RX = re.compile(r"(OAS2_\d{4}_MR1)/RAW/(mpr-\d+\.nifti\.(?:hdr|img))$")


def do_part(k):
    flag = os.path.join(OUT, f"done_part{k}.txt")
    if os.path.exists(flag):
        print(f"[skip] part{k}", flush=True); return
    t0 = time.time(); n = 0
    with urllib.request.urlopen(URL.format(k), timeout=120) as r, tarfile.open(fileobj=r, mode="r|gz") as tf:
        for mem in tf:
            m = RX.search(mem.name) if mem.isfile() else None
            if not m:
                continue
            d = os.path.join(OUT, m.group(1)); os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, m.group(2)), "wb") as f:
                f.write(tf.extractfile(mem).read())
            n += 1
    open(flag, "w").write(f"{n}\n")
    print(f"[part{k}] {n} files in {round(time.time() - t0)} s", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for k in [int(a) for a in sys.argv[1:]] or [1, 2]:
        for attempt in range(3):
            try:
                do_part(k); break
            except Exception as e:
                print(f"[part{k}] attempt {attempt + 1} failed: {e}", flush=True); time.sleep(30)
