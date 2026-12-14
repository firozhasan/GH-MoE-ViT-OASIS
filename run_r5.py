# -*- coding: utf-8 -*-
"""Round-5 (fifth review) GPU experiments, OASIS paper only. Each run is a fresh subprocess of src/train_cv.py and
finished runs are skipped, so the script can be re-launched after an interruption. Outputs go to results_r5/<group>/
and never into results_cv/, so the declared primary analysis is not changed.
  seeds      (M3) two extra training seeds on the same subject folds, six key models
  nested     (M5) inner 3-fold out-of-fold scores inside each outer training set (Hybrid, ResNet-50)
  leak3      (M7) three-class leakage experiment: fixed evaluation slices, equal budgets, 3 seeds
  partition  (M3) one repeated subject partition (repeat = 1), six key models
  hp         (M8) validation-only learning-rate sensitivity (x0.3, x3), outer test subjects never evaluated
Then:  python src/analyze_r5.py"""
import os, sys, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = ["hybrid", "swin", "resnet", "swin_dense", "ghmoe_conv", "vit_tiny_conv"]
F = range(5)


def job(group, exp, arch, fold, **kw):
    return {"group": group, "exp": exp, "arch": arch, "fold": fold, **kw}


JOBS = ([job("seeds", "t88m_age60", a, f, seed_rep=1) for a in KEY for f in F] +
        [job("leak3", "kag_age60", a, 0, leak=c, seed_rep=s) for s in range(3) for a in ("resnet", "hybrid")
         for c in ("isolated", "leaky")] +
        [job("nested", "t88m_age60", a, f, inner=i) for a in ("hybrid", "resnet") for f in F for i in range(3)] +
        [job("seeds", "t88m_age60", a, f, seed_rep=2) for a in KEY for f in F] +
        [job("partition", "t88m_age60", a, f, repeat=1) for a in KEY for f in F] +
        [job("hp", "t88m_age60", a, f, lr_mult=m, val_only=True) for a in ("hybrid", "swin", "resnet", "swin_dense")
         for m in (0.3, 3.0) for f in range(3)])


def tag(j):
    return (j["arch"] + (f"_leak-{j['leak']}" if j.get("leak") else "") + f"_f{j['fold']}"
            + (f"_r{j['repeat']}" if j.get("repeat") else "") + (f"_i{j['inner']}" if j.get("inner") is not None else "")
            + (f"_s{j['seed_rep']}" if j.get("seed_rep") else "") + (f"_lr{j['lr_mult']:g}" if j.get("lr_mult") else ""))


def out_dir(j):
    return os.path.join(HERE, "results_r5", j["group"], j["exp"])


def done(j):
    return os.path.exists(os.path.join(out_dir(j), tag(j) + "_results.json"))


def cmd(j):
    c = [sys.executable, "-X", "utf8", "src/train_cv.py", "--exp", j["exp"], "--arch", j["arch"],
         "--fold", str(j["fold"]), "--out", os.path.join("results_r5", j["group"])]
    for k in ("repeat", "seed_rep", "inner", "lr_mult"):
        if j.get(k) is not None:
            c += [f"--{k}", str(j[k])]
    if j.get("leak"):
        c += ["--leak", j["leak"]]
    if j.get("val_only"):
        c.append("--val_only")
    return c


if __name__ == "__main__":
    only = set(sys.argv[1:])
    todo = [j for j in JOBS if not done(j) and (not only or j["group"] in only)]
    print(f"{len(todo)} runs to do", flush=True)
    for k, j in enumerate(todo):
        os.makedirs(out_dir(j), exist_ok=True)
        t0 = time.time()
        with open(os.path.join(out_dir(j), f"log_{tag(j)}.txt"), "w", encoding="utf-8") as log:
            r = subprocess.run(cmd(j), cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        print(f"[{k + 1}/{len(todo)}] {j['group']}/{tag(j)} exit={r.returncode} {round(time.time() - t0)}s", flush=True)
    print("ALL_DONE", flush=True)
