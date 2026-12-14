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

# Exact weights that were checked, see "Pretrained models" in README.md.
MPNET=e8c3b32edf5434bc2275fc9bab85f82640a19130
MINILM=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
ELECTRA=8b9301757513f8a695920c334c3a9f365ebeb357
MINILM_CE=233902d25c440f23af6f7d6e94d2946bac0bee0a

rm -rf outputs/cache

"$PYTHON" scripts/step1_lexical.py                     # TF-IDF baseline and BM25
"$PYTHON" scripts/encode_text.py --model sentence-transformers/all-mpnet-base-v2 --revision "$MPNET" --name mpnet --batch_size 64
"$PYTHON" scripts/encode_text.py --model sentence-transformers/all-MiniLM-L6-v2 --revision "$MINILM" --name minilm

"$PYTHON" scripts/step2_dense.py --embeddings mpnet --epochs 30 --run_name dense_best        # dense retrieval
"$PYTHON" scripts/step2c_item_era.py                                                         # item era from item text
"$PYTHON" scripts/step3_features.py --name best --lists bm25 bm25_review tfidf_word tfidf_char dense_best --weights 2 1 1 0.5 3 \
  --dense_run dense_best --embeddings minilm mpnet --era
"$PYTHON" scripts/step4_rerank.py --name best --loss list --all_features --run_name network_best --cross_fit    # learning to rank
"$PYTHON" scripts/step5_lightgbm.py --name best --run_name lightgbm_best
"$PYTHON" scripts/step6_ensemble.py --name best --models lightgbm_best network_best --run_name blend_best --output blend_best_submission.csv
"$PYTHON" scripts/step7_cross_encoder.py --name best --base blend_best --model cross-encoder/ms-marco-electra-base \
  --revision "$ELECTRA" --review_tokens 64 --run_name cross_electra_64 --retrain_all --output cross_electra_64_submission.csv
"$PYTHON" scripts/step7_cross_encoder.py --name best --base blend_best --model cross-encoder/ms-marco-electra-base \
  --revision "$ELECTRA" --review_tokens 48 --item_tokens 256 --run_name cross_electra_i256 --retrain_all --output cross_electra_i256_submission.csv
"$PYTHON" scripts/step7_cross_encoder.py --name best --base blend_best --model cross-encoder/ms-marco-MiniLM-L6-v2 \
  --revision "$MINILM_CE" --review_tokens 128 --per_review mlp --run_name cross_pr_mlp_l6_128 --retrain_all \
  --output cross_pr_mlp_l6_128_submission.csv                                               # each review read on its own
"$PYTHON" scripts/step7b_cross_ensemble.py --name best --base blend_best --runs cross_electra_64 cross_electra_i256 \
  cross_pr_mlp_l6_128 --run_name cross_ens_electra_pr128 --output cross_ens_electra_pr128_submission.csv
"$PYTHON" scripts/step7c_era_prior.py --name best --scores cross_ens_electra_pr128 --run_name era_ens_electra_pr128 \
  --output era_ens_electra_pr128_submission.csv                                             # review dates vs item era
"$PYTHON" scripts/step7d_date_memory.py --name best --scores era_ens_electra_pr128 --model hgb --features v2 \
  --test_scale 1.5 --category_prior 1.0 \
  --run_name memory_ens_electra_pr128 --output memory_ens_electra_pr128_submission.csv      # training reviews of training gold items
"$PYTHON" scripts/step8_matching.py --name best --scores memory_ens_electra_pr128 --simulate network_best --temperature 0.85 \
  --output 2025150422_final.csv

"$PYTHON" scripts/check_submission.py outputs/*_submission.csv outputs/2025150422_final.csv
