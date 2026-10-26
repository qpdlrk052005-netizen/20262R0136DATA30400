# DATA304 2026 Fall: Windows setup starter

This is **only a setup scaffold**, NOT a retrieval model or Kaggle prediction solution. Follow the original `final_project.pdf` as the authoritative project rulebook.

## 1. Install apps (Windows 11)
- Python **3.11 (64-bit)**; check using `py -3.11 --version`.
- Git, VS Code (+ Python extension), current NVIDIA driver.
- Kaggle and GitHub accounts.

## 2. PowerShell in the unzipped project folder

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

## 3. Download only course-provided dataset files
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

## 4. Kaggle
Join the course competition from the PDF's link. **Set the Kaggle team name to the assigned User ID from `User_IDs.xlsx`**. Confirm the exact prediction CSV format using the instructor's dummy baseline/sample before submitting. Submissions are unlimited according to the PDF.

For optional command-line login:
```powershell
.\.venv\Scripts\python.exe -m pip install kaggle
.\.venv\Scripts\kaggle.exe auth login
```

Do not include any Kaggle credential file in this repository. CLI authentication is optional; using the Kaggle website is enough to prepare the account.

## 5. GitHub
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

## 6. Suggested deliverable for this week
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
