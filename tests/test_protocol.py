# -*- coding: utf-8 -*-
"""Round-5 protocol tests (M11). Run:  python -m pytest -q tests/test_protocol.py
  * subject isolation for every outer fold (repeats 0 and 1), every nested inner fold, and both leakage conditions
  * session isolation: the primary slice set holds only first sessions (MR1), one subject id per file
  * every saved primary prediction file tests exactly the subjects of its fold, and the pooled out-of-fold set
    covers all 198 subjects x 27 slices once
  * headline numbers quoted in the manuscript equal the values recomputed from the exported prediction files"""
import os, sys, json, glob, re
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from data_cv import cohort_subjects, fold_split, nested_split, leak_split
from analyze_cv import load, pooled
from analyze_subject import f1_macro_fast

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBJ, FILES, LAB = cohort_subjects("t88m", "age60")


@pytest.mark.parametrize("repeat", [0, 1])
@pytest.mark.parametrize("fold", range(5))
def test_outer_isolation(repeat, fold):
    tr, va, te = fold_split(SUBJ, LAB, fold, repeat=repeat)
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    assert sorted(tr + va + te) == sorted(SUBJ)


def test_test_folds_partition_cohort():
    tests = sum([fold_split(SUBJ, LAB, f)[2] for f in range(5)], [])
    assert sorted(tests) == sorted(SUBJ) and len(set(tests)) == 198


@pytest.mark.parametrize("fold", range(5))
def test_nested_never_touches_outer_test(fold):
    te = set(fold_split(SUBJ, LAB, fold)[2])
    inner_tests = []
    for i in range(3):
        a, b, c = nested_split(SUBJ, LAB, fold, i)
        assert not ((set(a) | set(b) | set(c)) & te)
        inner_tests += c
    assert len(inner_tests) == len(set(inner_tests)) == 198 - len(te)


@pytest.mark.parametrize("cond", ["isolated", "leaky"])
def test_leakage_design(cond):
    s, f, l = cohort_subjects("kag", "age60")
    it, man = leak_split(s, f, l, 0, cond)
    iso, _ = leak_split(s, f, l, 0, "isolated")
    assert [p for p, _ in it["test"]] == [p for p, _ in iso["test"]]          # identical evaluation slices
    assert [p for p, _ in it["val"]] == [p for p, _ in iso["val"]]            # identical validation
    n = lambda items: np.bincount([y for _, y in items], minlength=3).tolist()
    assert n(it["train"]) == n(iso["train"])                                  # equal per-class budgets
    assert not ({p for p, _ in it["test"]} & {p for p, _ in it["train"]})
    assert man["test_subjects_also_in_train"] == (len(man["subjects"]["test"]) if cond == "leaky" else 0)


def test_first_session_only():
    rx = re.compile(r"^(OAS1_\d{4})_z\d{3}\.png$")
    for s, fl in FILES.items():
        assert len(fl) == 27
        for p in fl:
            m = rx.match(os.path.basename(p)); assert m and m.group(1) == s
    raw = glob.glob(os.path.join(HERE, "data", "oasis_t88", "masked", "*MR2*"))
    assert not raw


def test_predictions_match_folds():
    R = load("t88m_age60")
    for arch, runs in R.items():
        for f, r in runs.items():
            te = set(fold_split(SUBJ, LAB, f)[2])
            assert set(r["subj"].tolist()) == te, (arch, f)
        y, p, s = pooled(runs)
        assert len(y) == 5346 and len(np.unique(s)) == 198


HEADLINE = {  # value quoted in the manuscript (3 decimals) -> recomputed from the exported predictions
    ("hybrid", "slice_f1"): 0.454, ("resnet", "slice_f1"): 0.475, ("swin", "slice_f1"): 0.452,
    ("swin_dense", "slice_f1"): 0.483, ("ghmoe", "slice_f1"): 0.390, ("ghmoe_conv", "slice_f1"): 0.443,
}


def test_headline_numbers():
    R = load("t88m_age60")
    for (arch, k), v in HEADLINE.items():
        y, p, s = pooled(R[arch])
        assert round(f1_macro_fast(y, p.argmax(1), 3), 3) == v, (arch, k)
    st = json.load(open(os.path.join(HERE, "results_r5", "stats.json")))
    assert round(st["subject"]["resnet"]["f1_macro"], 3) == 0.547
    assert round(st["subject"]["hybrid"]["auc_cdr0_vs_rest"], 3) == 0.746
