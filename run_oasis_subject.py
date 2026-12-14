# -*- coding: utf-8 -*-
"""Revision experiments for the OASIS paper: every architecture x 3 seeds under the
subject-isolated split (src/train_subject.py). Each run is a fresh subprocess; finished
runs are skipped, so the script can be re-launched after an interruption.
Then:  python src/analyze_subject.py   -> tables, statistics, figures."""
import os, sys, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHS = ["hybrid", "vit", "swin", "maxvit", "resnet", "efficientnet", "densenet",
         "simplecnn", "ghmoe", "ghmoe_conv"]
SEEDS = [0, 1, 2]
OUT = "results_subject"

if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, OUT), exist_ok=True)
    for seed in SEEDS:
        for arch in ARCHS:
            tag = f"oasis_{arch}_s{seed}"
            if os.path.exists(os.path.join(HERE, OUT, f"{tag}_results.json")):
                print(f"[skip] {tag}", flush=True); continue
            t0 = time.time()
            with open(os.path.join(HERE, OUT, f"log_{tag}.txt"), "w", encoding="utf-8") as log:
                r = subprocess.run([sys.executable, "-X", "utf8", "src/train_subject.py", "--arch", arch,
                                    "--seed", str(seed), "--out", OUT], cwd=HERE, stdout=log,
                                   stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            print(f"[{tag}] exit={r.returncode} {round(time.time() - t0)}s", flush=True)
    print("ALL_DONE", flush=True)
