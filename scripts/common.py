"""Shared data loading, text cleaning, validation folds, metrics and submission writing."""
import csv
import html
import json
import random
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / 'data' / 'project_release'
if not DEFAULT_DATA_DIR.is_dir():
    DEFAULT_DATA_DIR = ROOT / 'data'
OUTPUT_DIR = ROOT / 'outputs'
CACHE_DIR = OUTPUT_DIR / 'cache'
TOP_K = 10
N_FOLDS = 5

_MARKUP = re.compile(r'<[^>]{1,200}>|\[\[[^\]]*\]\]|https?://\S+')
_CODE = re.compile(r'[a-z0-9]+(?:[-_./][a-z0-9]+)+')
_WORD = re.compile(r'[a-z0-9]+')


def load_json(path):
    with Path(path).open('r', encoding='utf-8') as f:
        return json.load(f)


def load_data(data_dir=DEFAULT_DATA_DIR):
    data_dir = Path(data_dir)
    catalog = load_json(data_dir / 'catalog.json')
    train = load_json(data_dir / 'train_gold.json')
    test = load_json(data_dir / 'test_queries.json')
    with (data_dir / 'category_taxonomy.txt').open('r', encoding='utf-8') as f:
        taxonomy = [line.strip() for line in f if line.strip()]
    return catalog, train, test, taxonomy


def clean_text(text):
    """Decode HTML entities and drop HTML tags, [[VIDEOID:...]] markers and URLs."""
    return _MARKUP.sub(' ', html.unescape(text or ''))


def stem(word):
    """S-stemmer (Harman, 1991): folds plurals only, so model names and brands stay intact."""
    if len(word) > 3 and word[-1] == 's' and not word[-2].isdigit():
        if word.endswith('ies') and not word.endswith(('eies', 'aies')):
            return word[:-3] + 'y'
        if word.endswith('es') and not word.endswith(('aes', 'ees', 'oes')):
            return word[:-1]
        if not word.endswith(('us', 'ss')):
            return word[:-1]
    return word


def tokenize(text):
    """Lower-cased word tokens without stop words; 'RG-1400' yields rg, 1400 and the joined code rg1400."""
    text = text.lower()
    tokens = [stem(w) for w in _WORD.findall(text) if len(w) > 1 and w not in ENGLISH_STOP_WORDS]
    for code in _CODE.findall(text):
        joined = re.sub(r'[-_./]', '', code)
        if not joined.isdigit() and not joined.isalpha():
            tokens.append(joined)
    return tokens


def make_folds(n, n_folds=N_FOLDS, seed=42):
    """Fold id per training query. Fold 0 is the validation set; with 5 folds that is 16,000 / 4,000 queries."""
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    folds = np.empty(n, dtype=np.int64)
    for f in range(n_folds):
        folds[idx[f * n // n_folds:(f + 1) * n // n_folds]] = f
    return folds


def recall_curve(top_idx, gold_rows, ks=(10, 100, 500, 1000)):
    """Recall@k for ranked catalog-row arrays [n_queries, K] against the gold catalog rows."""
    hits = top_idx == np.asarray(gold_rows)[:, None]
    return {f'R@{k}': round(float(hits[:, :k].any(axis=1).mean()), 4) for k in ks if k <= top_idx.shape[1]}


def write_submission(path, query_ids, ranked_item_ids, catalog_ids):
    catalog_set = set(catalog_ids)
    fieldnames = ['query_id'] + [f'item_id_{r}' for r in range(1, TOP_K + 1)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for qid, ranked in zip(query_ids, ranked_item_ids):
            ranked = ranked[:TOP_K]
            assert len(set(ranked)) == TOP_K and all(i in catalog_set for i in ranked), qid
            row = {'query_id': qid}
            row.update({f'item_id_{r}': iid for r, iid in enumerate(ranked, start=1)})
            writer.writerow(row)
    print(f'Saved {len(query_ids):,} predictions to {path}')


def log_result(name, metrics):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / 'results.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps({'run': name, **metrics}) + '\n')
    print(f'[{name}]', metrics)
