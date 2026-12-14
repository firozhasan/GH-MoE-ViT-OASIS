# -*- coding: utf-8 -*-
"""Second-revision experiments: subject-level 5-fold CV (src/train_cv.py). Each run is a fresh subprocess and
finished runs are skipped, so the script can be re-launched after an interruption. Runs on the official T88 data
take priority as soon as src/prep_oasis_official.py has finished; until then the community-data runs proceed.
Then:  python src/analyze_cv.py"""
import os, sys, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "results_cv"
FOLDS = range(5)
MAIN = ["hybrid", "vit", "swin", "maxvit", "resnet", "efficientnet", "densenet", "simplecnn", "ghmoe", "ghmoe_conv"]
ABLATIONS = ["swin_dense", "hybrid_nogate", "hybrid_dense", "hybrid_nofusion", "hybrid_nomonitor", "vit_tiny_conv"]
REGULARISED = ["swin_reg", "hybrid_reg"]
FOCUS = ["hybrid", "ghmoe_conv", "swin", "resnet"]
JOBS = ([("t88m_age60", a, f) for a in MAIN + ABLATIONS + REGULARISED for f in FOLDS] +
        [("t88u_age60", a, f) for a in FOCUS for f in FOLDS] +
        [(e, a, f) for e in ("kag_all", "kag_age60") for a in FOCUS for f in FOLDS])


def done(exp, arch, fold):
    return os.path.exists(os.path.join(HERE, OUT, exp, f"{arch}_f{fold}_results.json"))


def t88_ready():
    return all(os.path.exists(os.path.join(HERE, "data", "oasis_t88", f"done_disc{k}.txt")) for k in range(1, 13))


if __name__ == "__main__":
    while True:
        todo = [j for j in JOBS if not done(*j)]
        if not todo:
            break
        ready = t88_ready()
        pick = next((j for j in todo if ready or not j[0].startswith("t88")), None)
        if pick is None:
            time.sleep(60); continue
        exp, arch, fold = pick
        os.makedirs(os.path.join(HERE, OUT, exp), exist_ok=True)
        t0 = time.time()
        with open(os.path.join(HERE, OUT, exp, f"log_{arch}_f{fold}.txt"), "w", encoding="utf-8") as log:
            r = subprocess.run([sys.executable, "-X", "utf8", "src/train_cv.py", "--exp", exp, "--arch", arch,
                                "--fold", str(fold), "--out", OUT], cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        print(f"[{exp}/{arch}_f{fold}] exit={r.returncode} {round(time.time() - t0)}s", flush=True)
        if r.returncode != 0:
            JOBS.remove(pick)                              # do not loop on a failing run; inspect its log
    print("ALL_DONE", flush=True)
