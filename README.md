# DATA304 2026 Fall final project: Which Product Are These Reviews About?

For each test instance (five reviews of one product) this repository ranks the full 50,000-item catalog and submits the 10 most likely product IDs. The metric is Recall@10. `final_project.pdf` is the authoritative project rulebook.

## Reproducing the results

1. Install Python and the packages as described in sections 1 and 2 below.
2. Put `catalog.json`, `train_gold.json`, `test_queries.json` and `category_taxonomy.txt` in `data/project_release/` (or directly in `data/`).
3. Run the whole pipeline. On Windows use Git Bash.

   ```bash
   bash run_all.sh                 # or: bash run_all.sh /path/to/python
   ```

Every model is trained from the raw files, so no intermediate file or checkpoint has to be downloaded. `run_all.sh` deletes `outputs/cache` first, which makes each run start from scratch. Validation metrics are appended to `outputs/results.jsonl`, and `environment-freeze.txt` lists the exact package versions.

A full run took 37 minutes on an RTX 3050 Laptop GPU (4 GB) with 16 GB of RAM and needs about 10 GB of disk for `outputs/cache`. The pipeline was run with CUDA; the CPU fallback has not been run end to end and will be much slower.

| Output in `outputs/` | Method | Produced by |
| --- | --- | --- |
| `tfidf_submission.csv` | Word TF-IDF baseline | `scripts/step1_lexical.py` |
| `bm25_submission.csv` | Field-weighted BM25 | `scripts/step1_lexical.py` |
| `dense_submission.csv` | Dense retrieval: SVD + self-trained bi-encoder | `scripts/step2_dense.py` |
| `pairwise_submission.csv` | BM25 + dense candidates, pair-wise learning to rank | `scripts/step4_rerank.py` |
| `network_submission.csv` | All retrievers and features, list-wise neural reranker | `scripts/step4_rerank.py` |
| `lightgbm_submission.csv` | All retrievers and features, LightGBM LambdaMART | `scripts/step5_lightgbm.py` |
| `final_submission.csv` | Final model: blend of the two rerankers above | `scripts/step6_ensemble.py` |

Kaggle expects the name `studentID_final.csv`. Rename the file you upload, or pass `--output studentID_final.csv` to `step6_ensemble.py`. `run_all.sh` ends with `scripts/check_submission.py`, which checks the header, row order, 10 distinct IDs per row and catalog membership of every file.

### Pipeline

1. **Lexical retrieval** (`step1_lexical.py`). HTML tags, video markers and URLs are removed, and model numbers such as `RG-1400` are kept as joined tokens. Scores all 50,000 items exactly with plain BM25, field-weighted BM25, BM25 per review, word TF-IDF and character n-gram TF-IDF.
2. **Dense retrieval** (`step2_dense.py`). TF-IDF is reduced by truncated SVD, and two small towers are trained from scratch with a contrastive loss over in-batch and BM25 hard negatives. Two softmax classifiers predict the category of reviews and of items.
3. **Candidates and features** (`step3_features.py`). Retriever lists are merged by Reciprocal Rank Fusion, then each query-item pair gets lexical, dense, per-review, exact-match, category, rank and item features, including hubness corrections computed from all reviews without labels.
4. **Neural reranking** (`step4_rerank.py`). A small network over the candidates. The second submission uses BM25 and dense features with the pair-wise loss `-log sigma(s(q, d+) - s(q, d-))`; the ensemble member uses all features with the list-wise softmax loss.
5. **LambdaMART reranking** (`step5_lightgbm.py`). Selected by Recall@10 on the validation fold, then retrained on all training queries.
6. **Final ensemble** (`step6_ensemble.py`). Reranker scores are standardized within each query and blended with a weight chosen on the validation fold.

### Validation protocol

The 20,000 training queries are split into 5 folds with seed 42, and fold 0 (4,000 queries) is the validation set. BM25, the bi-encoder and the reranking network were tuned on the other folds. Fold 0 selects the LightGBM settings, the number of trees and epochs, and the blend weight, so validation scores of the rerankers are slightly optimistic and Kaggle is the reference. Models that learn from labels are cross-fitted: encoder and classifier `f` are trained without fold `f`, and only they score the queries of fold `f`. Features of training queries therefore behave like features of test queries, and rerankers do not learn to trust an overfitted score. Gold items are never added to candidate lists.

### Project rules

- **Data:** only the provided files are read, including the unlabeled reviews in `test_queries.json`, which the project allows. Nothing is downloaded at run time.
- **Pretrained models:** none. All weights are learned here from the provided training pairs; LightGBM is used only as a training algorithm.
- **LLM APIs:** none. No review text leaves the machine, and no script prints review text.
- **Catalog:** predictions rank all 50,000 items. `step6_ensemble.py --exclude_train_items` is an opt-in experiment and is not part of the default run.
- **Randomness:** Python, NumPy and PyTorch seeds are fixed in `scripts/set_seed.py`, and LightGBM runs in deterministic mode with a fixed thread count. GPU floating-point summation can still move near-tied ranks slightly between machines.

## Setup notes

### 1. Install apps (Windows 11)
- Python **3.11 (64-bit)**; check using `py -3.11 --version`.
- Git, VS Code (+ Python extension), current NVIDIA driver.
- Kaggle and GitHub accounts.

### 2. PowerShell in the unzipped project folder

You can use `.venv\Scripts\python.exe` directly without activating the environment or changing PowerShell execution policy.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
nvidia-smi
# NVIDIA driver permitting, use the official PyTorch selector to choose Windows / Pip / Python / CUDA.
# Example for cu126 builds (verify compatibility on https://pytorch.org/get-started/locally/):
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe scripts\check_env.py
```

If GPU installation cannot be completed immediately, install the official Windows CPU-only PyTorch build and defer GPU verification; do not silently assume CUDA works. CUDA toolkit is not normally required for the prebuilt PyTorch wheel; check your NVIDIA driver and PyTorch selector first.

### 3. Download only course-provided dataset files
Use the project PDF's data link. Put the following into the project's `data` directory without renaming:

- `catalog.json` (expected 50,000 product metadata records)
- `train_gold.json` (expected 20,000 labeled instances)
- `test_queries.json` (expected 19,858 unlabeled instances)
- `category_taxonomy.txt` (expected 500 paths)

Also retrieve `User_IDs.xlsx`, the official dummy sample submission, and any instructor-provided documentation. Keep all class data and credentials out of GitHub.

```powershell
.\.venv\Scripts\python.exe scripts\inspect_data.py
```

This prints file presence and schema information only, not review text. Since actual data structure may differ, warnings about count recognition may require a local inspection.

### 4. Kaggle
Join the course competition from the PDF's link. **Set the Kaggle team name to the assigned User ID from `User_IDs.xlsx`**. Confirm the exact prediction CSV format using the instructor's dummy baseline/sample before submitting. Submissions are unlimited according to the PDF.

For optional command-line login:
```powershell
.\.venv\Scripts\python.exe -m pip install kaggle
.\.venv\Scripts\kaggle.exe auth login
```

Do not include any Kaggle credential file in this repository. CLI authentication is optional; using the Kaggle website is enough to prepare the account.

### 5. GitHub
Create a **private** GitHub repository named exactly `20262R0136DATA30400` under your account (repo URL is `https://github.com/Your_GitHub_ID/20262R0136DATA30400`). Install Git and then:

```powershell
git init
git add .gitignore README.md requirements-core.txt scripts data/.gitkeep outputs/.gitkeep models/.gitkeep
git commit -m "Initialize DATA304 reproducible environment"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_ID/20262R0136DATA30400.git
git push -u origin main
```

Configure `git config --global user.name` and `user.email` once if not already configured. Check `git status` and `git ls-files`: course data, `.venv`, and API tokens **must not** be tracked.

Project grading includes 2% extra credit for at least 10 GitHub commits before the deadline. Make genuine, incremental commits as you work; there is no need to manufacture 10 empty commits.

### 6. Suggested deliverable for this week
- Python and virtual environment run from this folder.
- Packages import and GPU test succeeds (or GPU blocker is identified).
- All four data files are present and readable locally.
- GitHub repository is private and safe from data/credential leakage.
- Kaggle account joined, assigned team User ID set.
- Version snapshot saved using `.\.venv\Scripts\python.exe -m pip freeze > environment-freeze.txt`.
- Know the sample submission format, but **no model training is required** this week.

## Mandatory project restrictions
- NO external datasets or web-scraped product data.
- Only permitted external LLM API is GPT-4o mini, maximum 1,000 calls; save API prompts and outputs. Never send reviews, paraphrases, or summaries to external LLMs.
- Verify pretrained models have not been fine-tuned on Amazon product data.
- Final reporting must compare BM25, dense retrieval, and learning-to-rank fine-tuning; that is a later step.
- Final score uses Recall@10; submit 10 distinct item IDs per test case.
- GitHub runnable reproducibility and the final report in English (max 8 pages) are graded.
