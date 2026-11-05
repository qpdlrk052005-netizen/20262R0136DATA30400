#!/usr/bin/env bash
# Reproduces every submission file from the raw data. Usage: bash run_all.sh [python executable]
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -ge 1 ]; then
  PYTHON="$1"
elif [ -x .venv/Scripts/python.exe ]; then
  PYTHON=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ]; then
  PYTHON=.venv/bin/python
else
  PYTHON=python
fi

rm -rf outputs/cache

"$PYTHON" scripts/step1_lexical.py                     # TF-IDF baseline and BM25
"$PYTHON" scripts/step2_dense.py                       # dense retrieval

"$PYTHON" scripts/step3_features.py --name search --lists bm25 dense
"$PYTHON" scripts/step4_rerank.py --name search --loss pair --run_name pairwise        # second submission

"$PYTHON" scripts/step3_features.py --name ensemble --lists bm25 bm25_review tfidf_word tfidf_char dense --weights 2 1 1 0.5 3
"$PYTHON" scripts/step4_rerank.py --name ensemble --loss list --all_features --run_name network
"$PYTHON" scripts/step5_lightgbm.py                    # third submission
"$PYTHON" scripts/step6_ensemble.py                    # final submission

"$PYTHON" scripts/check_submission.py outputs/*_submission.csv
