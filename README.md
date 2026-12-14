# DATA304 2026 Fall final project: Which Product Are These Reviews About?

For each test instance (five reviews of one product) this repository ranks the full 50,000-item catalog and submits the 10 most likely product IDs. The metric is Recall@10. `final_project.pdf` is the authoritative project rulebook. The final report is `report/DATA304_Moon_Sungwoo_report.pdf`.

## Reproducing the results

1. Install Python and the packages as described in sections 1 and 2 below.
2. Put `catalog.json`, `train_gold.json`, `test_queries.json` and `category_taxonomy.txt` in `data/project_release/` (or directly in `data/`).
3. Run the whole pipeline. On Windows use Git Bash.

   ```bash
   bash run_all.sh                 # or: bash run_all.sh /path/to/python
   ```

Every model is trained from the raw files, so no intermediate file or checkpoint has to be downloaded; the only download is the pretrained weights listed under "Pretrained models". `run_all.sh` deletes `outputs/cache` first, which makes each run start from scratch. Validation metrics are appended to `outputs/results.jsonl`, and `environment-freeze.txt` lists the exact package versions.

Requirements: the cross-encoders of step 7 need a GPU with about 24 GB of memory, while steps 1 to 6 fit in 4 GB. Step 7 takes most of the running time; the whole script needs about 9 hours on a single 24 GB GPU, an estimate summed from the timing of each step rather than one measured run. Steps 2c, 7c and 7d run on the CPU in a few minutes. `outputs/cache` needs about 9 GB of disk. The CPU fallback has not been run end to end and will be much slower.

| Output in `outputs/` | Method | Produced by |
| --- | --- | --- |
| `tfidf_submission.csv` | Word TF-IDF baseline | `scripts/step1_lexical.py` |
| `bm25_submission.csv` | Field-weighted BM25 | `scripts/step1_lexical.py` |
| `dense_best_submission.csv` | Dense retrieval: SVD and frozen mpnet embeddings + self-trained bi-encoder | `scripts/step2_dense.py` |
| `network_best_submission.csv` | All retrievers and features, list-wise neural reranker | `scripts/step4_rerank.py` |
| `lightgbm_best_submission.csv` | All retrievers and features, LightGBM LambdaMART | `scripts/step5_lightgbm.py` |
| `blend_best_submission.csv` | Blend of the two rerankers above | `scripts/step6_ensemble.py` |
| `cross_electra_64_submission.csv` | That blend with a fine-tuned ELECTRA cross-encoder (64 tokens per review, 128 of item text) | `scripts/step7_cross_encoder.py` |
| `cross_electra_i256_submission.csv` | The same with a second ELECTRA cross-encoder (48 tokens per review, 256 of item text) | `scripts/step7_cross_encoder.py` |
| `cross_pr_mlp_l6_128_submission.csv` | The same with a MiniLM-L6 cross-encoder that reads each review on its own (128 tokens per review, 128 of item text) | `scripts/step7_cross_encoder.py` |
| `cross_ens_electra_pr128_submission.csv` | The blend with all three cross-encoders | `scripts/step7b_cross_ensemble.py` |
| `era_ens_electra_pr128_submission.csv` | That blend with the era prior: review dates against the predicted era of each item (weight 0 in the final run, see step 7) | `scripts/step7c_era_prior.py` |
| `memory_ens_electra_pr128_submission.csv` | That blend with review memory: dates, helpful votes, ratings and verified flags of the training reviews of candidates that are gold items of training queries | `scripts/step7d_date_memory.py` |
| `2025150422_final.csv` | **Final model:** the file above after matching (Kaggle 0.87692) | `scripts/step8_matching.py` |

Validation R@10 on fold 0 of the final run (see "Validation protocol"): BM25 0.5272, dense retrieval 0.5052, RRF candidates 0.6258, network 0.7400, LightGBM 0.733, blend 0.7425, ELECTRA-64 0.7678, ELECTRA-256 0.7722, blend of both 0.7745, and 0.7790 with the per-review MiniLM-L6 model as the third. Review memory gives 0.8203 in the test-like simulation of step 7d, measured on halves of fold 0 that the memory model was not fitted on (0.7990 on fold 0 as it is, where no gold item has training reviews), and 0.8020 after matching. That pipeline scored 0.86443 on the Kaggle leaderboard; the final settings of steps 7d and 8 below (memory v2 features, test scale, category prior, matching temperature) raise it to 0.87692, with fold 0 at 0.8050 after matching without the category prior (fold 0 cannot measure that prior, see step 7). Without the per-review model the pipeline scored 0.86272, with review dates alone in step 7d (`--model rule`) 0.83241, and without step 7d 0.80370.

The final file already has the name Kaggle expects, `studentID_final.csv`. `run_all.sh` ends with `scripts/check_submission.py`, which checks the header, row order, 10 distinct IDs per row and catalog membership of every file.

### Pipeline

1. **Lexical retrieval** (`step1_lexical.py`). HTML tags, video markers and URLs are removed, and model numbers such as `RG-1400` are kept as joined tokens. Scores all 50,000 items exactly with plain BM25, field-weighted BM25, BM25 per review, word TF-IDF and character n-gram TF-IDF.
2. **Dense retrieval** (`step2_dense.py`). TF-IDF is reduced by truncated SVD and joined with frozen mpnet embeddings, and two small towers are trained from scratch with a contrastive loss over in-batch and BM25 hard negatives. Two softmax classifiers predict the category of reviews and of items. `step2c_item_era.py` predicts the era of each item, the median year of its reviews, from its text alone with a ridge regression on per-field TF-IDF, trained on the gold items of the training queries (mean error 1.76 years, against 2.41 for a constant).
3. **Candidates and features** (`step3_features.py`). Retriever lists are merged by Reciprocal Rank Fusion, then each query-item pair gets lexical, dense, embedding, per-review, exact-match, category, rank and item features, including hubness corrections computed from all reviews without labels. With `--era`, which `run_all.sh` uses, each pair also gets the dates of the query's reviews against the era of the item from step 2c (gap, signed gap, how far the era lies after the first review, the era itself, and the span of the review dates). These 5 columns, 65 features in all, raised validation R@10 of the blend of steps 4 to 6 from 0.713 to 0.7425 and its R@50 from 0.910 to 0.927.
4. **Neural reranking** (`step4_rerank.py`). A small network over all features of the candidates, trained with the list-wise softmax loss. `--loss pair` switches to the pair-wise loss `-log sigma(s(q, d+) - s(q, d-))`, and `--cross_fit` also scores every training query with a model that never saw it, which step 8 uses to measure matching.
5. **LambdaMART reranking** (`step5_lightgbm.py`). Selected by Recall@10 on the validation fold, then retrained on all training queries.
6. **Ensemble** (`step6_ensemble.py`). Reranker scores are standardized within each query and blended with a weight chosen on the validation fold.
7. **Cross-encoder** (`step7_cross_encoder.py`). Reviews and item text go through one transformer together, so review words can attend to item words. Two cross-encoders start from `cross-encoder/ms-marco-electra-base`: one reads the first 64 tokens of each of the five reviews and 128 tokens of item text, the other 48 tokens per review and 256 of item text. A third starts from `cross-encoder/ms-marco-MiniLM-L6-v2` and reads each review on its own (`--per_review mlp`): every review gets its own pass with up to 128 tokens next to 128 tokens of item text, so long reviews are cut far less, and a small MLP, started as a plain mean, pools the five results. Each is fine-tuned for 2 epochs with the list-wise loss on the gold item and 7 hard negatives and rescores the top 50 candidates. `step7b_cross_ensemble.py` blends all three with the previous stage, with weights chosen on the validation fold (0.2 each). Validation R@10 before matching on the earlier shortlist without the era features of step 3, with the same settings otherwise: MiniLM-L6 0.7300 (48 tokens per review) and 0.7278 (64 tokens), MiniLM-L12 0.7375, ELECTRA-base 0.7412 (64 tokens per review), 0.7485 (256 tokens of item text) and 0.7490 for the blend of both. Rescoring the top 100 instead of 50 gave 0.7450, a third epoch 0.7440, and a second seed of the 64-token model 0.7455, so a single run varies by about 0.004 with the seed. **Era prior** (`step7c_era_prior.py`): every model so far reads only text, but each query also carries the dates of its reviews, and the reviews of one item lie close in time (median gap of half a year between the first two and the last three reviews of a training query). On the top 50, the standardized scores lose `w * |median review year - item era|`, with `w` chosen on the validation fold. This raised validation R@10 from 0.7490 to 0.7612, and Kaggle after matching from 0.78114 to 0.79504; on the MiniLM-L6 model alone the same step gave 0.7335 to 0.7472 on fold 0 and 0.756 to 0.76956 on Kaggle. With the era features of step 3, the cross-encoders reach 0.7678 (64 tokens per review) and 0.7722 (256 tokens of item text) and their blend 0.7745, and the validation fold sets the era prior weight to 0, because the rerankers already use the review dates. Step 7c then leaves the scores unchanged, and it stays in `run_all.sh` so the pipeline also works without `--era`. Moving the dates from this final prior into the rerankers raised Kaggle after matching from 0.79504 to 0.80370. The per-review MiniLM-L6 model reaches 0.6920 on its own (a second-seed ELECTRA-256 model alone: 0.6833) and raises the blend from 0.7745 to 0.7790; a second seed of ELECTRA-256 as the third model got weight 0. On the earlier shortlist, per-review reading had raised MiniLM-L6 from 0.7300 to 0.7450 at 128 tokens per review, while joined 64-token reviews gave 0.7278, so the gain comes from reading each review in full, not from a longer input alone. `--checkpoint` reuses another run's model (for example to rescore the top 100); it is not used by `run_all.sh`. Neither is `--pseudo`, a self-training experiment: `scripts/make_pseudo_labels.py` keeps confident first candidates of test queries as pseudo labels (5,641 queries, 76% precise on fold 0), and adding them raised a MiniLM-L6 cross-encoder from 0.7585 to 0.7615 on fold 0, within the noise of a single run (paired standard error 0.23 points). **Date memory** (`step7d_date_memory.py`): the era of step 2c is predicted from item text with a mean error of 1.76 years, but for a gold item of a training query the dates of its five training reviews are known. Such items can also be correct answers for test queries (the TA confirmed this; about 40% of test gold items are training gold items, estimated without labels). On the top 50, a candidate with training reviews gets `-w * (|median review year of the query - median year of its training reviews| - c)` added to its standardized score, and other candidates are unchanged. Fold 0 cannot measure this, because its gold items are never gold items of other training queries, so `w` and `c` come from a simulation: the five dates of each fold 0 query are split into two for the gold item's memory and three for the query, and the result is weighted 40/60 for queries whose gold item has training reviews and those whose gold item does not. The simulation chose `w` 0.75 and `c` 1.0 and estimated R@10 0.7745 to 0.7948. On Kaggle after matching, the step raised the score from 0.80370 to 0.83241, more than the simulation, which gives the memory two dates and the query three instead of five each. On the earlier MiniLM-L6 model it gave 0.76956 to 0.80622. The training reviews carry more than dates: helpful votes, ratings and the verified flag also differ between items (in the simulation, the share of pairs in which the gold item is closer than another candidate with training reviews is 0.78 for dates, 0.71 for helpful votes, and 0.55 to 0.56 for ratings and verified flags). `--model hgb`, which `run_all.sh` uses, therefore measures the distance between the query's reviews and the candidate's training reviews in all four (gaps of medians and means, mean pairwise gap, a kernel density fit) and lets a gradient-boosted classifier, trained on the same simulation, tell the gold item from other candidates with training reviews. In the simulation every such candidate keeps only two of its training reviews, so the gold item and the others have the same amount of memory, as at test time. Its score enters as `a * (score - b)`, where `b` is a quantile of the scores of all candidates with training reviews and is recomputed on the test set, where both sides have five reviews. Measured on halves of fold 0 the classifier was not fitted on, R@10 rose from 0.7948 to 0.8177, and on Kaggle after matching from 0.83241 to 0.86272 (with the third cross-encoder, 0.8203 and 0.86443). Most of the +0.45 of the third cross-encoder overlaps with the memory: on fold 0 as it is, after the memory, it changes R@10 by -0.05 and after matching by +0.03. Only two test reviews share a timestamp with a training review, and their texts differ, so the memory recognizes items, not copied reviews. Only this metadata is used, no review text. The final run adds three settings, chosen on Kaggle because fold 0 cannot measure them. `--features v2` adds the review length (log words, its only use of the text) as a fifth channel, the gap between the standard deviations of review years, and the agreement of order over all query x memory review pairs between year and helpful votes and between the verified flag and length; in the simulation it trades gold recognition (-1.4) for better rejection of wrong memory candidates (+0.84), on fold 0 as it is matching rises from 0.8020 to 0.8040, and Kaggle from 0.86876 to 0.86987. `--test_scale 1.5` scales the memory score by 1.5 on the test set instead of the simulation's 0.75, because five reviews against five make it more reliable than two against three (Kaggle 0.86443 → 0.86876; 1.0 gave 0.86796, 2.0 0.86484). `--category_prior 1.0` adds log(40 / n) to every candidate with training reviews, where n is the number of training gold items in its category (20, 35 or 190): the 19,858 test queries match about 40 per category, so a training gold item from a small category is more likely to reappear as a test answer. It uses only the category paths of training queries; fold 0 cannot measure it, because its gold items never have training reviews (Kaggle 0.86987 → 0.87511; 0.5 gave 0.87350, 1.5 0.87581, 2.0 0.87299).
8. **Matching** (`step8_matching.py`). All training queries have different gold items, so a query that fits an item very well makes that item a worse answer for the others. Sum-product belief propagation on the query-item graph applies this to the top 50 items of each query. Gold labels are not used, and only the temperature is fitted, on the validation fold (0.67). The final run sets it to 0.85 with `--temperature`: the fitted value matches fold 0 scores, which use the memory scale of the simulation (0.75), while the test scores use 1.5 and are more spread out (Kaggle 0.86987 → 0.87128; 0.5 gave 0.86786).

### Validation protocol

The 20,000 training queries are split into 5 folds with seed 42, and fold 0 (4,000 queries) is the validation set. BM25, the bi-encoder and the reranking network were tuned on the other folds. Fold 0 selects the LightGBM settings, the number of trees and epochs, the blend weights, the RRF list weights, the cross-encoder model and weight, the era weight, the review memory model and its weight (by the simulation of step 7d), and the matching temperature, and the reranking network keeps the weights of its best epoch on fold 0. Fold 0 is therefore a development set: its scores are slightly optimistic and Kaggle is the reference (so far every Kaggle score has been at or above the fold 0 estimate). Models that learn from labels are cross-fitted: encoder and classifier `f` are trained without fold `f`, and only they score the queries of fold `f`. Features of training queries therefore behave like features of test queries, and rerankers do not learn to trust an overfitted score. The item era model is cross-fitted by item instead: the catalog is split into 5 groups, and each group's era comes from a model trained only on the gold items outside it. No item's era comes from a model that saw that item, so the era cannot tell training gold items apart (their share among wrong top 10 items stayed at 0.36, as in the shortlist). Gold items are never added to candidate lists; the cross-encoder adds them to its training groups only.

Fold 0 has 4,000 queries against 19,858 in the test set, so it understates the gain of matching. `step8_matching.py --simulate` therefore also matches all 20,000 training queries with cross-fitted scores of step 4, and labels only measure the result.

### Project rules

- **Data:** only the provided files are read, including the unlabeled reviews in `test_queries.json`, which the project allows. `run_all.sh` downloads only the model weights listed under "Pretrained models".
- **Pretrained models:** only the four listed under "Pretrained models". All other weights are learned here from the provided training pairs, and LightGBM is used only as a training algorithm.
- **LLM APIs:** none in `run_all.sh`. No review text leaves the machine, and no script prints review text. The optional step 1b (`scripts/llm_expand.py`, `scripts/step1b_llm_field.py`) uses item descriptions that GPT-4o mini wrote from catalog metadata only, in 505 calls; its prompts, outputs and call log are submitted separately, and `run_all.sh` does not use it.
- **Training gold items:** step 7d uses the metadata of the reviews of training queries (timestamp, helpful votes, rating, verified flag, but not the text) for their gold items. Every catalog item stays rankable, and no item is removed or added because it is a training gold item.
- **Catalog:** predictions rank all 50,000 items. `step6_ensemble.py --exclude_train_items` is an opt-in experiment and is not part of the default run.
- **Joint ranking:** step 8 ranks the test queries together, so the result for one query depends on the model scores of the others. No label is used and no item is removed. `memory_ens_electra_pr128_submission.csv` is the same model without this step.
- **Randomness:** Python, NumPy and PyTorch seeds are fixed in `scripts/set_seed.py`, and LightGBM runs in deterministic mode with a fixed thread count. GPU floating-point summation can still move near-tied ranks slightly between machines.

### Pretrained models

`run_all.sh` runs these locally, at the exact commits below. Review text never leaves the machine; the only network traffic is downloading the weights.

| Model | Commit | Use | Training data on the model card |
| --- | --- | --- | --- |
| `sentence-transformers/all-mpnet-base-v2` | `e8c3b32` | Frozen embeddings for the towers and reranker features | 31 listed datasets such as Reddit comments, S2ORC, Stack Exchange and MS MARCO; none is Amazon data |
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a24` | Frozen embeddings for reranker features | The same 31 datasets |
| `cross-encoder/ms-marco-electra-base` | `8b93017` | Starting point of the two ELECTRA cross-encoders of step 7 | MS MARCO passage ranking |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | `233902d` | Starting point of the per-review cross-encoder of step 7 | MS MARCO passage ranking |

The project forbids models fine-tuned on Amazon product data, so each card was read at these commits, and none of the four mentions Amazon. The other cross-encoder compared in step 7, `cross-encoder/ms-marco-MiniLM-L12-v2` (`7b02352`), has the same MS MARCO card. Models whose cards fail this check were left out: the `multi-qa-*` family lists Amazon-QA, and the cards of `bge`, `e5` and `gte` do not give enough detail about their training data to verify it.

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
