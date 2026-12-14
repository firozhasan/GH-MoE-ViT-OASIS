#!/usr/bin/env bash
# Round-5 finishing pipeline: run after run_r5.py (and src/xai_r5.py) have finished, with the GPU otherwise idle.
set -e
cd "$(dirname "$0")"
PY="python -X utf8"
$PY src/compute_cost_r5.py          # needs an idle GPU (timing)
$PY src/xai_fig_r5.py               # Fig. 8
$PY src/analyze_r5.py               # seeds / partition / nested / leak3 / hp
$PY src/make_r5_figures.py          # Figs. 1, 3, 4, 5
$PY -m pytest -q tests/test_protocol.py -p no:cacheprovider
$PY build_paper_r4.py
$PY build_response_r5.py
echo FINISH_DONE
